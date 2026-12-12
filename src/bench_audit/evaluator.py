import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold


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


def fit_meta_classifier(
    truth,
    stage_scores,
    thresholds,
    max_fpr=0.025,
    calibration_folds=5,
):
    X_all = np.column_stack([
        np.asarray(stage_scores[name], dtype=float) for name in STAGE_NAMES
    ])
    val = truth[truth["split"] == "val"]
    y_val = val["is_contaminated"].to_numpy(dtype=int)
    X_val = X_all[val.index]

    if len(np.unique(y_val)) < 2:
        norm = np.column_stack([
            np.asarray(stage_scores[name], dtype=float) / max(thresholds[name], 1e-6)
            for name in STAGE_NAMES
        ])
        meta_scores = np.clip(norm.max(axis=1) / 2.0, 0.0, 1.0)
        return None, 0.5, meta_scores

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=1.0, class_weight="balanced", random_state=42)),
    ])
    class_counts = np.bincount(y_val, minlength=2)
    usable_folds = min(calibration_folds, int(class_counts.min()))
    if usable_folds >= 2:
        oof_probs = np.empty(len(y_val), dtype=float)
        splitter = StratifiedKFold(
            n_splits=usable_folds,
            shuffle=True,
            random_state=42,
        )
        for train_pos, cal_pos in splitter.split(X_val, y_val):
            fold_clf = Pipeline([
                ("scaler", StandardScaler()),
                (
                    "lr",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        random_state=42,
                        max_iter=1000,
                    ),
                ),
            ])
            fold_clf.fit(X_val[train_pos], y_val[train_pos])
            oof_probs[cal_pos] = fold_clf.predict_proba(X_val[cal_pos])[:, 1]
        val_probs = oof_probs
    else:
        clf.fit(X_val, y_val)
        val_probs = clf.predict_proba(X_val)[:, 1]

    clf.fit(X_val, y_val)
    all_probs = clf.predict_proba(X_all)[:, 1]

    candidates = []
    for t in np.linspace(0.10, 0.95, 86):
        m = threshold_metrics(y_val, val_probs, float(t))
        candidates.append((m, float(t)))
    eligible = [(m, t) for m, t in candidates if m["FPR"] <= max_fpr]
    pool = eligible if eligible else candidates
    _, chosen_t = max(pool, key=lambda pair: (pair[0]["F1"], -pair[1]))
    clf.calibration_summary = {
        "calibration_examples": int(len(y_val)),
        "calibration_folds": int(usable_folds),
        "calibration_class_counts": {
            "clean": int(class_counts[0]),
            "contaminated": int(class_counts[1]),
        },
        "out_of_fold_threshold": float(chosen_t),
        "out_of_fold_fpr": float(threshold_metrics(y_val, val_probs, float(chosen_t))["FPR"]),
        "threshold_candidates": "validation FPR constrained",
    }
    return clf, float(chosen_t), all_probs


def _leak_recall_breakdown(test_df, predicted):
    matrix = {}
    for leak_type in ["exact", "buried", "noisy", "paraphrased"]:
        mask = test_df["leak_type"].to_numpy() == leak_type
        matrix[leak_type] = float(predicted[mask].mean()) if mask.any() else 0.0
    clean_mask = test_df["leak_type"].to_numpy() == "clean"
    matrix["clean"] = float(predicted[clean_mask].mean()) if clean_mask.any() else 0.0
    return matrix


def evaluate_on_test(
    truth,
    stage_scores,
    thresholds,
    max_fpr=0.025,
    calibration_folds=5,
):
    test = truth[truth["split"] == "test"].copy()
    y_test = test["is_contaminated"].to_numpy(dtype=int)
    metrics = {}
    predictions = {}
    norm_scores = {}

    for stage_name in STAGE_NAMES:
        scores = np.asarray(stage_scores[stage_name][test.index], dtype=float)
        predicted = (scores >= thresholds[stage_name]).astype(int)
        predictions[stage_name] = predicted
        norm_scores[stage_name] = scores / max(thresholds[stage_name], 1e-6)
        base = threshold_metrics(y_test, scores, thresholds[stage_name])
        roc_auc, pr_auc = auc_scores(y_test, scores)
        base["ROC-AUC"] = roc_auc
        base["PR-AUC"] = pr_auc
        metrics[stage_name] = {
            "metrics": base,
            "leak_type_recall": _leak_recall_breakdown(test, predicted),
        }

    # Continuous threshold-normalized score for lexical Data Funnel (Stage 1 + Stage 2)
    funnel_scores = np.maximum(
        norm_scores["Stage 1: Exact N-gram"],
        norm_scores["Stage 2: MinHash-LSH"],
    )
    funnel_pred = (
        predictions["Stage 1: Exact N-gram"] | predictions["Stage 2: MinHash-LSH"]
    )
    funnel_base = threshold_metrics(y_test, funnel_scores, 1.0)
    funnel_roc, funnel_pr = auc_scores(y_test, funnel_scores)
    funnel_base["ROC-AUC"] = funnel_roc
    funnel_base["PR-AUC"] = funnel_pr
    metrics["Data Funnel (Stage 1 + Stage 2)"] = {
        "metrics": funnel_base,
        "leak_type_recall": _leak_recall_breakdown(test, funnel_pred),
    }

    # Validation-calibrated Logistic Regression Meta-Classifier (Stages 1–4)
    meta_clf, meta_t, all_meta_probs = fit_meta_classifier(
        truth,
        stage_scores,
        thresholds,
        max_fpr=max_fpr,
        calibration_folds=calibration_folds,
    )
    thresholds["Calibrated Meta-Classifier (Stages 1–4)"] = float(meta_t)
    test_meta_probs = all_meta_probs[test.index]
    meta_pred = (test_meta_probs >= meta_t).astype(int)
    meta_base = threshold_metrics(y_test, test_meta_probs, meta_t)
    meta_roc, meta_pr = auc_scores(y_test, test_meta_probs)
    meta_base["ROC-AUC"] = meta_roc
    meta_base["PR-AUC"] = meta_pr
    metrics["Calibrated Meta-Classifier (Stages 1–4)"] = {
        "metrics": meta_base,
        "leak_type_recall": _leak_recall_breakdown(test, meta_pred),
    }

    test["meta_probability"] = test_meta_probs
    test["meta_pred"] = meta_pred
    if meta_clf is not None:
        lr = meta_clf.named_steps["lr"]
        test.attrs["meta_calibration"] = {
            **getattr(meta_clf, "calibration_summary", {}),
            "coefficients": {
                name: float(coefficient)
                for name, coefficient in zip(STAGE_NAMES, lr.coef_[0])
            },
        }
    else:
        test.attrs["meta_calibration"] = {
            "calibration_examples": int(len(truth[truth["split"] == "val"])),
            "calibration_folds": 0,
            "out_of_fold_threshold": float(meta_t),
        }
    return metrics, test


def ground_truth_metric(y_true, predicted):
    y_true = np.asarray(y_true)
    predicted = np.asarray(predicted)
    return threshold_metrics(y_true, predicted, 0.5)
