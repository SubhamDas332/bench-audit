from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class AuditConfig:
    seed: int = 42
    corpus_dataset: str = "HuggingFaceFW/fineweb"
    corpus_config: str = "sample-10BT"
    num_corpus_docs: int = 8000
    eval_dataset: str = "cais/mmlu"
    num_eval_items: int = 800
    leaks_per_type: int = 40
    val_ratio: float = 0.25
    window_words: int = 80
    window_stride: int = 40
    stage1_ngram_n: int = 8
    stage2_shingle_n: int = 5
    stage2_num_perm: int = 128
    stage2_bands: int = 32
    stage3_embed_model: str = "BAAI/bge-small-en-v1.5"
    stage4_llm_model: str = "Qwen/Qwen2.5-1.5B"
    simulate_lora_contamination: bool = True
    max_fpr: float = 0.025
    threshold_grid_steps: int = 37
    output_dir: str = "reports/8k"
    asset_dir: str = "assets/8k"
    checkpoint_dir: str = "reports/8k/checkpoints"
    lsh_benchmark_sizes: list[int] | None = None
    lsh_benchmark_query_count: int = 8
    lsh_retrieval_mode: str = "hybrid"
    calibration_folds: int = 5
    progress_interval: int = 1000

    @classmethod
    def from_yaml(cls, path: str) -> "AuditConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        allowed = cls.__dataclass_fields__
        unknown = set(data) - set(allowed)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        cfg = cls(**data)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.num_corpus_docs <= 0 or self.num_eval_items <= 0:
            raise ValueError("Document and evaluation item counts must be positive")
        if self.leaks_per_type * 4 > self.num_eval_items:
            raise ValueError("Four leakage tiers exceed num_eval_items")
        if not 0 < self.val_ratio < 1:
            raise ValueError("val_ratio must be in (0, 1)")
        if self.stage2_num_perm % self.stage2_bands:
            raise ValueError("stage2_num_perm must be divisible by stage2_bands")
        if self.stage2_num_perm // self.stage2_bands < 1:
            raise ValueError("Each LSH band must contain at least one row")
        if not 0 <= self.max_fpr <= 1:
            raise ValueError("max_fpr must be in [0, 1]")
        if self.progress_interval < 1:
            raise ValueError("progress_interval must be positive")
        if self.lsh_benchmark_query_count < 1:
            raise ValueError("lsh_benchmark_query_count must be positive")
        if self.lsh_retrieval_mode not in {"pure-lsh", "exact", "hybrid"}:
            raise ValueError("lsh_retrieval_mode must be pure-lsh, exact, or hybrid")
        if self.calibration_folds < 2:
            raise ValueError("calibration_folds must be at least 2")
        if self.lsh_benchmark_sizes is not None:
            if not self.lsh_benchmark_sizes:
                raise ValueError("lsh_benchmark_sizes cannot be empty")
            if any(size < 1 or size > self.num_corpus_docs for size in self.lsh_benchmark_sizes):
                raise ValueError("Benchmark sizes must be within the configured corpus size")
            if sorted(set(self.lsh_benchmark_sizes)) != self.lsh_benchmark_sizes:
                raise ValueError("lsh_benchmark_sizes must be strictly increasing")
