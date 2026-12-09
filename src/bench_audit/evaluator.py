import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, precision_score, recall_score
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score


STAGE_NAMES = [
    "Stage 1: Exact N-gram",
    "Stage 2: MinHash-LSH",
    "Stage 3: Dense Embeddings",
    "Stage 4: Behavioral Probing",
]


def threshold_metrics(y_true, scores, threshold):
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    predicted = (scores >= threshold).astype(int)
    fp = int(((predicted == 1) & (y_true == 0)).sum())
    clean = int((y_true == 0).sum())
    fpr = fp / clean if clean else 0.0
    return {
        "Precision": float(precision_score(y_true, predicted, zero_division=0)),
        "Recall": float(recall_score(y_true, predicted, zero_division=0)),
        "F1": float(f1_score(y_true, predicted, zero_division=0)),
        "FPR": float(fpr),
        "Accuracy": float(accuracy_score(y_true, predicted)),
    }


def sweep_thresholds(truth, stage_scores, thresholds, max_fpr):
    sweep_rows = []
    calibrated = {}
    val = truth[truth["split"] == "val"].copy()
    y_val = val["is_contaminated"].to_numpy(dtype=int)
    for stage_name in STAGE_NAMES:
        scores = np.asarray(stage_scores[stage_name][val.index], dtype=float)
        candidates = []
        for threshold in thresholds:
            metrics = threshold_metrics(y_val, scores, float(threshold))
            row = {"Stage": stage_name, "Threshold": float(threshold), **metrics}
            sweep_rows.append(row)
            candidates.append((metrics, float(threshold)))
        eligible = [(m, t) for m, t in candidates if m["FPR"] <= max_fpr]
        pool = eligible if eligible else candidates
        _, chosen = max(pool, key=lambda pair: (pair[0]["F1"], -pair[1]))
        calibrated[stage_name] = float(chosen)
    return pd.DataFrame(sweep_rows), calibrated


def auc_scores(y_true, scores):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    if len(np.unique(y_true)) < 2:
        return 0.5, 0.0
    return (
        float(roc_auc_score(y_true, scores)),
        float(average_precision_score(y_true, scores)),
    )


def evaluate_on_test(truth, stage_scores, thresholds):
    test = truth[truth["split"] == "test"].copy()
    y_test = test["is_contaminated"].to_numpy(dtype=int)
    metrics = {}
    predictions = {}

    for stage_name in STAGE_NAMES:
        scores = np.asarray(stage_scores[stage_name][test.index], dtype=float)
        predicted = (scores >= thresholds[stage_name]).astype(int)
        predictions[stage_name] = predicted
        base = threshold_metrics(y_test, scores, thresholds[stage_name])
        roc_auc, pr_auc = auc_scores(y_test, scores)
        base["ROC-AUC"] = roc_auc
        base["PR-AUC"] = pr_auc
        matrix = {}
        for leak_type in ["exact", "buried", "noisy", "paraphrased"]:
            mask = test["leak_type"].to_numpy() == leak_type
            matrix[leak_type] = float(predicted[mask].mean()) if mask.any() else 0.0
        clean_mask = test["leak_type"].to_numpy() == "clean"
        matrix["clean"] = float(predicted[clean_mask].mean()) if clean_mask.any() else 0.0
        metrics[stage_name] = {"metrics": base, "leak_type_recall": matrix}

    data_predictions = {
        "Data Funnel (Stage 1 OR Stage 2)": (
            predictions["Stage 1: Exact N-gram"] |
            predictions["Stage 2: MinHash-LSH"]
        ),
        "Full Hybrid Pipeline (Stage 1 OR Stage 2 OR Stage 3 OR Stage 4)": (
            predictions["Stage 1: Exact N-gram"] |
            predictions["Stage 2: MinHash-LSH"] |
            predictions["Stage 3: Dense Embeddings"] |
            predictions["Stage 4: Behavioral Probing"]
        ),
    }
    for name, predicted in data_predictions.items():
        fp = int(((predicted == 1) & (y_test == 0)).sum())
        clean_count = int((y_test == 0).sum())
        base = {
            "Precision": float(precision_score(y_test, predicted, zero_division=0)),
            "Recall": float(recall_score(y_test, predicted, zero_division=0)),
            "F1": float(f1_score(y_test, predicted, zero_division=0)),
            "FPR": fp/clean_count if clean_count else 0.0,
        }
        matrix = {}
        for leak_type in ["exact", "buried", "noisy", "paraphrased"]:
            mask = test["leak_type"].to_numpy() == leak_type
            matrix[leak_type] = float(predicted[mask].mean()) if mask.any() else 0.0
        clean_mask = test["leak_type"].to_numpy() == "clean"
        matrix["clean"] = float(predicted[clean_mask].mean()) if clean_mask.any() else 0.0
        metrics[name] = {"metrics": base, "leak_type_recall": matrix}
    return metrics, test


def ground_truth_metric(y_true, predicted):
    y_true = np.asarray(y_true)
    predicted = np.asarray(predicted)
    return threshold_metrics(y_true, predicted, 0.5)
