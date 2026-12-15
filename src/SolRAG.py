"""SolRAG: soft hierarchical indexing and probability-weighted retrieval."""

import logging
import math

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from torch.nn import functional as F
from tqdm import tqdm

from .embedding_store import EmbeddingStore
from .senet import SENetDSI

logger = logging.getLogger(__name__)


def semantic_graph(embeddings, knn, device):
    """Symmetrize cosine kNN edges and normalize with D^(-1/2) A D^(-1/2)."""
    n = len(embeddings)
    if n < 2:
        raise ValueError("At least two chunks are required")
    vectors = normalize(embeddings)
    model = NearestNeighbors(n_neighbors=min(knn + 1, n), metric="cosine")
    distances, indices = model.fit(vectors).kneighbors(vectors)
    edges = {}
    for i, (neighbors, row) in enumerate(zip(indices, distances)):
        for j, distance in zip(neighbors[1:], row[1:]):
            key = tuple(sorted((i, int(j))))
            edges[key] = max(edges.get(key, -math.inf), 1.0 - distance)
    pairs = torch.tensor(list(edges), dtype=torch.long, device=device).T
    weights = torch.tensor(list(edges.values()), dtype=torch.float32, device=device)
    adj = torch.sparse_coo_tensor(
        torch.cat((pairs, pairs.flip(0)), dim=1), weights.repeat(2), (n, n)
    ).coalesce()
    degree = adj.sum(dim=1).to_dense()
    if (degree < 0).any():
        raise ValueError("Negative weighted degree; check the corpus and embedding model")
    factor = degree.pow(-0.5)
    factor.masked_fill_(torch.isinf(factor), 0)
    return factor[:, None] * adj * factor[None, :]


def min_max_normalize(values):
    lo, hi = values.min(), values.max()
    return np.ones_like(values) if lo == hi else (values - lo) / (hi - lo)


class SolRAG:
    def __init__(self, config, encoder, ner, device, cache_dir):
        self.config = config
        self.device = device
        self.ner = ner
        self.store = EmbeddingStore(encoder, cache_dir, config)

    def index(self, passages):
        cfg = self.config
        self.passages = passages
        self.embeddings = self.store.cached("chunks", passages)
        self.entities = self.ner.vocabulary(passages, self.store.directory, cfg.spacy_model)
        if self.entities:
            self.entity_embeddings = self.store.cached("entities", self.entities)
        self.x = torch.as_tensor(self.embeddings, dtype=torch.float32, device=self.device)
        self.adj = semantic_graph(self.embeddings, cfg.knn, self.device)
        self.model = SENetDSI(self.x.shape[1], cfg).to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.model.train()
        for epoch in range(cfg.epochs):
            tau = max(cfg.tau_end, cfg.tau_start - (cfg.tau_start - cfg.tau_end) * (epoch / cfg.epochs))
            optimizer.zero_grad()
            loss, entropy, penalty = self.model.se_loss(self.x, self.adj, tau)
            loss.backward()
            optimizer.step()
            if epoch == 0 or (epoch + 1) % 50 == 0 or epoch + 1 == cfg.epochs:
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite SENet loss")
                logger.info("Epoch %d/%d: DSI %.5f, orthogonality %.5f, tau %.4f",
                            epoch + 1, cfg.epochs, entropy.item(), penalty.item(), tau)
        self.model.eval()
        self._extract_index()

    @torch.no_grad()
    def _extract_index(self):
        cfg = self.config
        if cfg.preset.extraction_seed is not None:
            torch.manual_seed(cfg.preset.extraction_seed)
        assignments, _ = self.model.encoder(self.x, self.adj, cfg.tau_extract)
        # The hierarchy is learned jointly. Retrieval uses the layer nearest the chunks.
        self.assignments = assignments
        anchor = assignments[0]
        self.prototypes = F.normalize(anchor.T @ self.x, dim=1).cpu().numpy()
        self.memberships = anchor.cpu().numpy()
        self.members = [np.flatnonzero(column > cfg.membership_threshold)
                        for column in self.memberships.T]
        if not any(len(ids) for ids in self.members):
            raise RuntimeError("No active communities at the membership threshold")
        logger.info("Hierarchy %s: %d active leaf-adjacent communities",
                    cfg.preset.widths, sum(bool(len(ids)) for ids in self.members))

        # Cache the query-independent part of the first GCN. Only the query and
        # its neighbors acquire new messages in the augmented graph.
        self.gcn = self.model.encoder.layers[0].gcn
        self.projected = self.gcn.linear(self.x)
        self.aggregated = torch.sparse.mm(self.adj, self.projected)
        self.row_sums = torch.sparse.sum(self.adj, dim=1).to_dense()[:, None]

    @torch.no_grad()
    def _query_gnn_scores(self, query):
        similarities = np.dot(self.embeddings, query)
        sharp = np.exp(-(1.0 - similarities) / 0.3)
        top = np.argsort(similarities)[::-1][:self.config.knn]
        valid = top[sharp[top] >= 0.1]
        ids = torch.as_tensor(valid, device=self.device)
        weights = torch.as_tensor(sharp[valid], device=self.device)[:, None]
        q = torch.as_tensor(query, device=self.device)[None, :]
        messages = self.aggregated / self.row_sums.masked_fill(self.row_sums == 0, 1.0)
        query_message = torch.zeros_like(q)
        if len(valid):
            messages[ids] = ((self.aggregated[ids] + weights * self.gcn.linear(q))
                             / (self.row_sums[ids] + weights))
            query_message = (weights * self.projected[ids]).sum(dim=0, keepdim=True) / weights.sum()
        nodes = self.gcn.activate(torch.cat((self.x, q)), torch.cat((messages, query_message)))
        scores = F.normalize(nodes[-1:], dim=1) @ F.normalize(nodes[:-1], dim=1).T
        return ((scores[0] + 1.0) / 2.0).cpu().numpy()

    def _seed_entities(self, names):
        names = sorted({name.lower() for name in names})
        if not names or not self.entities:
            return {}
        similarities = self.entity_embeddings @ self.store.encode(names).T
        seeds = {}
        for column in similarities.T:
            best = int(column.argmax())
            if column[best] >= self.config.entity_sim_threshold:
                seeds.setdefault(best, float(column[best]))
        return seeds

    def _coarse_grained_matching(self, query):
        scores = self.prototypes @ query
        candidates = {}
        for j in np.argsort(scores)[::-1]:
            for i in self.members[j]:
                weighted = float(scores[j]) * float(self.memberships[i, j])
                candidates[i] = max(candidates.get(i, 0.0), weighted)
        return candidates

    def _fine_grained_matching(self, query, candidates, gnn_scores, seeds):
        cfg = self.config
        ids = list(candidates)
        dense = self.embeddings[ids] @ query
        graph = gnn_scores[ids]
        if len(ids) > 1:
            dense = min_max_normalize(dense)
            graph = min_max_normalize(graph)
        scores = {}
        for pos, i in enumerate(ids):
            text = self.passages[i].lower()
            bonus = 0.0
            for entity, weight in seeds.items():
                name = self.entities[entity].lower()
                if name and name in text:
                    bonus += weight * math.log(1 + text.count(name))
            fine = cfg.w_base * dense[pos] + cfg.w_gnn * graph[pos] + math.log(1 + bonus)
            scores[int(i)] = float(cfg.gamma_coarse * candidates[i] + cfg.gamma_fine * fine)
        ranked = sorted(scores, key=scores.get, reverse=True)[:cfg.retrieval_top_k]
        return ranked, [scores[i] for i in ranked]

    def retrieve(self, questions):
        queries = self.store.encode([q["pseudo_content"] for q in questions])
        entities = self.ner.extract([q["question"] for q in questions])
        results = []
        for question, query, names in tqdm(zip(questions, queries, entities, strict=True),
                                           total=len(questions), desc="Retrieval"):
            candidates = self._coarse_grained_matching(query)
            ranked, scores = self._fine_grained_matching(
                query, candidates, self._query_gnn_scores(query), self._seed_entities(names)
            )
            results.append({
                "id": question["id"], "question": question["question"],
                "gold_answer": question["answer"], "chunk_ids": ranked,
                "sorted_passage": [self.passages[i] for i in ranked],
                "sorted_passage_scores": scores,
            })
        return results
