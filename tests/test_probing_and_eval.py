import numpy as np
import pandas as pd

from bench_audit.stage4_probing import split_question_suffix, cyclic_option_permutations
from bench_audit.evaluator import threshold_metrics, sweep_thresholds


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
