import numpy as np
import pandas as pd
from pathlib import Path

from bench_audit.stage4_probing import split_question_suffix, cyclic_option_permutations
from bench_audit.evaluator import (
    fit_meta_classifier,
    threshold_metrics,
    sweep_thresholds,
)
from bench_audit.config import AuditConfig
from bench_audit.checkpoints import load_array_checkpoint, save_array_checkpoint
from bench_audit.report import write_markdown


def test_question_split_is_50_50():
    prefix, suffix = split_question_suffix("one two three four")
    assert prefix == "one two"
    assert suffix == "three four"


def test_cyclic_permutation_tracks_shifted_answer():
    choices = ["a", "b", "c", "d"]
    perms = list(cyclic_option_permutations(choices, answer_idx=1))
    assert len(perms) == 4
    assert perms[0][2] == 1
    assert perms[1][2] == 0
    assert perms[2][2] == 3
    assert perms[3][2] == 2


def test_ground_truth_threshold_metrics():
    y = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    metrics = threshold_metrics(y, scores, 0.5)
    assert metrics["F1"] == 1.0
    assert metrics["FPR"] == 0.0


def test_threshold_sweep_calibrates_on_val_only():
    truth = pd.DataFrame({
        "split": ["val"]*4 + ["test"]*4,
        "is_contaminated": [1,1,0,0]*2,
    })
    stage_scores = {
        "Stage 1: Exact N-gram": np.array([0.9,0.8,0.2,0.1,0.9,0.1,0.1,0.1]),
        "Stage 2: MinHash-LSH": np.array([0.8,0.7,0.3,0.2,0.8,0.2,0.2,0.2]),
        "Stage 3: Dense Embeddings": np.array([0.7,0.6,0.4,0.3,0.7,0.3,0.3,0.3]),
        "Stage 4: Behavioral Probing": np.array([0.6,0.5,0.5,0.4,0.6,0.4,0.4,0.4]),
    }
    sweep, thresholds = sweep_thresholds(
        truth, stage_scores, np.linspace(0.05, 0.95, 19), 0.025
    )
    assert set(thresholds) == set(stage_scores)
    assert len(sweep) == 19*4


def test_100k_config_is_valid_and_isolated():
    config_path = Path(__file__).parents[1] / "configs" / "audit_100k.yaml"
    config = AuditConfig.from_yaml(str(config_path))
    assert config.num_corpus_docs == 100000
    assert config.output_dir == "reports/100k"
    assert config.asset_dir == "assets/100k"
    assert config.checkpoint_dir == "reports/100k/checkpoints"
    assert config.lsh_benchmark_sizes[-1] == 100000
    assert config.lsh_benchmark_query_count == 100
    assert config.lsh_retrieval_mode == "hybrid"
    assert config.calibration_folds == 5


def test_smoke_config_is_valid_and_lightweight():
    config_path = Path(__file__).parents[1] / "configs" / "audit_smoke.yaml"
    config = AuditConfig.from_yaml(str(config_path))
    assert config.num_corpus_docs == 100
    assert config.num_eval_items == 40
    assert config.output_dir == "reports/smoke"


def test_meta_classifier_uses_validation_only_oof_thresholding():
    truth = pd.DataFrame({
        "split": ["val"] * 10 + ["test"] * 4,
        "is_contaminated": [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0],
    })
    stage_scores = {
        name: np.asarray(
            [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05,
             0.85, 0.15, 0.75, 0.25],
            dtype=float,
        )
        for name in (
            "Stage 1: Exact N-gram",
            "Stage 2: MinHash-LSH",
            "Stage 3: Dense Embeddings",
            "Stage 4: Behavioral Probing",
        )
    }
    thresholds = {name: 0.5 for name in stage_scores}
    clf, threshold, all_probs = fit_meta_classifier(
        truth,
        stage_scores,
        thresholds,
        max_fpr=0.025,
        calibration_folds=5,
    )
    assert clf is not None
    assert 0.10 <= threshold <= 0.95
    assert all_probs.shape == (14,)


def test_array_checkpoint_round_trip_and_key_validation(tmp_path):
    checkpoint = tmp_path / "stage.npz"
    expected = np.asarray([0.1, 0.9])
    save_array_checkpoint(checkpoint, "fingerprint-a", scores=expected)
    loaded = load_array_checkpoint(checkpoint, "fingerprint-a")
    np.testing.assert_array_equal(loaded["scores"], expected)
    assert load_array_checkpoint(checkpoint, "fingerprint-b") is None


def test_report_includes_run_config_and_retrieval_resources(tmp_path):
    report_path = tmp_path / "audit_report.md"
    payload = {
        "corpus_size": 100000,
        "evaluation_items": 800,
        "seed": 42,
        "corpus_sha256": "abc123",
        "configuration": {"num_corpus_docs": 100000},
        "thresholds": {},
        "test_evaluation": {},
        "lsh_benchmark": [{
            "corpus_size": 100000,
            "num_windows": 300000,
            "index_build_seconds": 12.5,
            "brute_index_build_seconds": 2.5,
            "lsh_mean_ms": 0.5,
            "brute_mean_ms": 10.0,
            "candidate_reduction_ratio": 0.9,
            "retrieval_recall": 1.0,
            "lsh_bucket_recall": 0.75,
            "peak_ram_gib": 3.0,
        }],
        "accuracy_impact": {},
        "resource_measurements": {
            "peak_process_rss_gib": 4.0,
            "final_rss_gib": 2.0,
            "total_elapsed_seconds": 120.0,
            "stages": {"stage2": {"elapsed_seconds": 30.0}},
        },
    }
    write_markdown(report_path, payload)
    text = report_path.read_text(encoding="utf-8")
    assert "Corpus documents: 100000" in text
    assert "LSH-bucket recall" in text
    assert "12.50 | 2.50 | 0.5000" in text
    assert "Peak process RSS: 4.00 GiB" in text
