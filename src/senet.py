"""Euclidean SENet and its differentiable structural entropy objective."""

import torch
from torch import nn
from torch.nn import functional as F


def gumbel_softmax(logits, temperature):
    # The main implementation samples on the CPU, including at index extraction.
    uniform = torch.rand(logits.size())
    noise = -torch.log(-torch.log(uniform + 1e-20) + 1e-20)
    return F.softmax((logits + noise.to(logits.device)) / temperature, dim=-1)


def graph_top_k(scores, k):
    indices = scores.topk(min(k + 1, scores.size(1)), dim=-1).indices
    mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, indices, True)
    mask.fill_diagonal_(False)
    return scores.masked_fill(~mask, 0.0).to_sparse_coo()


class EuclideanGraphConvolution(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(dim)

    def forward(self, x, adj):
        projected = self.linear(self.dropout(x))
        return self.activate(x, adj @ projected)

    def activate(self, features, messages):
        return F.leaky_relu(self.ln(messages + features))


class EuclideanAssigner(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.LeakyReLU(), nn.Linear(dim, width)
        )

    def forward(self, features, temperature):
        return gumbel_softmax(self.mlp(features), temperature)


class SENetLayer(nn.Module):
    def __init__(self, dim, width, dropout):
        super().__init__()
        self.gcn = EuclideanGraphConvolution(dim, dropout)
        self.assigner = EuclideanAssigner(dim, width)

    def forward(self, x, adj, temperature):
        features = self.gcn(x, adj)
        membership = self.assigner(features, temperature)
        parent_x = membership.T @ features
        parent_adj = membership.T @ (adj @ membership)
        return parent_x, parent_adj, membership


class SENet(nn.Module):
    def __init__(self, dim, widths, dropout):
        super().__init__()
        self.layers = nn.ModuleList(SENetLayer(dim, k, dropout) for k in widths)
        self.leaf_gcn = EuclideanGraphConvolution(dim, dropout)

    def forward(self, x, adj, temperature):
        assignments = []
        adjacencies = [adj]
        for layer in self.layers:
            x, adj, membership = layer(x, adj, temperature)
            assignments.append(membership)
            adjacencies.append(adj)
        return assignments, adjacencies


class SENetDSI(nn.Module):
    def __init__(self, dim, config):
        super().__init__()
        self.encoder = SENet(dim, config.preset.widths, config.dropout)
        self.config = config

    @staticmethod
    def orthogonality(assignments):
        loss = 0.0
        for membership in assignments:
            gram = membership.T @ membership
            normed = gram / (torch.norm(gram, p="fro") + 1e-8)
            identity = torch.eye(gram.size(0), device=gram.device)
            target = identity / gram.new_tensor(gram.size(0)).sqrt()
            loss = loss + torch.norm(normed - target, p="fro")
        return loss / len(assignments)

    @staticmethod
    def structural_entropy(assignments, adjacencies, eps=1e-6):
        child = adjacencies[0].to_dense()
        volume = child.sum()
        loss = 0.0
        for membership, parent in zip(assignments, adjacencies[1:]):
            child_volume = child.sum(dim=1)
            parent_volume = parent.sum(dim=1)
            boundary = child_volume - child.diag()
            log_ratio = torch.log2((child_volume[:, None] + eps) / (parent_volume[None, :] + eps))
            expected = (membership * log_ratio).sum(dim=1)
            loss = loss - torch.sum((boundary / volume) * expected)
            child = parent
        return loss

    def se_loss(self, x, adj, temperature):
        features = F.normalize(self.encoder.leaf_gcn(x, adj), dim=-1)
        scores = torch.softmax((features @ features.T) * 10.0, dim=-1)
        virtual = graph_top_k(scores, self.config.virtual_knn)
        assignments, adjacencies = self.encoder(x, self.config.alpha * virtual + adj, temperature)
        entropy = self.structural_entropy(assignments, adjacencies)
        penalty = self.orthogonality(assignments)
        return entropy + self.config.ortho_weight * penalty, entropy, penalty
