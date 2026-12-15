"""Main-run presets. Widths are ordered from the leaves upwards."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    widths: tuple[int, ...]
    extraction_seed: int | None = None


PRESETS = {
    "popqa": Preset((40,), 2026),
    "hotpotqa": Preset((40,)),
    "2wikimultihop": Preset((40,)),
    "musique": Preset((40, 8), 2026),
}


@dataclass(frozen=True)
class SolRAGConfig:
    dataset_name: str
    embedding_model: str = "sentence-transformers/all-mpnet-base-v2"
    spacy_model: str = "en_core_web_trf"
    llm_model: str = "gpt-4o-mini"
    seed: int = 42
    epochs: int = 2000
    lr: float = 0.005
    weight_decay: float = 1e-4
    dropout: float = 0.5
    knn: int = 10
    virtual_knn: int = 8
    alpha: float = 0.01
    ortho_weight: float = 0.05
    tau_start: float = 1.0
    tau_end: float = 0.05
    tau_extract: float = 0.2
    membership_threshold: float = 0.1
    entity_sim_threshold: float = 0.6
    gamma_coarse: float = 0.4
    gamma_fine: float = 0.6
    w_base: float = 0.8
    w_gnn: float = 0.2
    retrieval_top_k: int = 3
    batch_size: int = 128
    max_workers: int = 5

    @property
    def preset(self):
        return PRESETS[self.dataset_name]
