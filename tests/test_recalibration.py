import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bench_audit.checkpoints import save_array_checkpoint, stage_cache_key
from bench_audit.config import AuditConfig
from bench_audit.evaluator import STAGE_NAMES
from scripts.recalibrate import _validate_artifacts


def _write_recalibration_fixture(tmp_path):
    experiment_root = tmp_path / "experiments" / "final_csr"
    truth_root = tmp_path / "reports"
    run_dir = experiment_root / "8k"
    score_dir = run_dir / "scores"
    score_dir.mkdir(parents=True)
    truth_dir = truth_root / "final_8k"
    truth_dir.mkdir(parents=True)

    config = AuditConfig()
    config_data = asdict(config)
    config_path = run_dir / "audit_final_8k.yaml"
    config_path.write_text(yaml.safe_dump(config_data), encoding="utf-8")
    corpus_sha = "a" * 64

    labels = np.zeros(800, dtype=np.int8)
    labels[:40] = 1
    labels[200:320] = 1
    split = np.asarray(["val"] * 200 + ["test"] * 600)
    truth = pd.DataFrame({
        "item_id": np.arange(800),
        "split": split,
        "is_contaminated": labels,
        "leak_type": np.where(labels == 1, "exact", "clean"),
        "formatted_text": [f"evaluation query {index}" for index in range(800)],
    })
    truth.to_json(truth_dir / "ground_truth.jsonl", orient="records", lines=True)

    archive_report = {
        "configuration": config_data,
        "corpus_size": config.num_corpus_docs,
        "evaluation_items": 800,
        "corpus_sha256": corpus_sha,
        "calibration": {"split_counts": {"val": 200, "test": 600}},
    }
    (run_dir / "audit_report.json").write_text(
        json.dumps(archive_report), encoding="utf-8"
    )
    queries = truth["formatted_text"].tolist()
    for stage, name in enumerate(STAGE_NAMES, start=1):
        key = stage_cache_key(
            f"stage{stage}", config_data, corpus_sha, queries
        )
        arrays = {
            "scores": np.linspace(0.0, 1.0, 800, dtype=np.float64),
        }
        if stage == 2:
            arrays["benchmark"] = np.asarray("[]")
        if stage == 4:
            arrays["base_correct"] = np.zeros(800, dtype=np.uint8)
            arrays["lora_correct"] = np.ones(800, dtype=np.uint8)
        save_array_checkpoint(score_dir / f"stage{stage}.npz", key, **arrays)
    return experiment_root, truth_root


def test_recalibration_artifacts_validate_alignment_and_checkpoint_keys(tmp_path):
    experiment_root, truth_root = _write_recalibration_fixture(tmp_path)
    artifacts = _validate_artifacts(
        "8k", experiment_root=experiment_root, truth_root=truth_root
    )
    assert artifacts["truth"].shape[0] == 800
    assert len(artifacts["checkpoint_keys"]) == 4
    assert artifacts["scores"]["Stage 4: Behavioral Probing"].shape == (800,)
    assert artifacts["scores"]["base_correct"].dtype == np.uint8


def test_recalibration_rejects_checkpoint_key_mismatch(tmp_path):
    experiment_root, truth_root = _write_recalibration_fixture(tmp_path)
    metadata = experiment_root / "8k" / "scores" / "stage2.json"
    metadata.write_text(json.dumps({"key": "mismatch"}), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint key does not match"):
        _validate_artifacts(
            "8k", experiment_root=experiment_root, truth_root=truth_root
        )
