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
    y_true = _validate_labels(y_true)
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or scores.shape != y_true.shape:
        raise ValueError("scores must be a one-dimensional array aligned with labels")
    if not np.isfinite(scores).all():
        raise ValueError("scores must contain only finite values")
    if np.isnan(threshold):
        raise ValueError("threshold must not be NaN")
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


def _validate_labels(y_true):
    labels = np.asarray(y_true)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("calibration labels must be a nonempty one-dimensional array")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must contain only binary values 0 and 1")
    return labels.astype(np.int8, copy=False)


def _validate_max_fpr(max_fpr):
    if isinstance(max_fpr, (bool, np.bool_)):
        raise ValueError("max_fpr must be a finite number in [0, 1]")
    try:
        value = float(max_fpr)
    except (TypeError, ValueError) as error:
        raise ValueError("max_fpr must be a finite number in [0, 1]") from error
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("max_fpr must be a finite number in [0, 1]")
    return value


def select_threshold(y_true, scores, max_fpr):
    """Choose the deterministic best-F1 threshold satisfying the hard FPR limit."""
    labels = _validate_labels(y_true)
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.shape != labels.shape:
        raise ValueError("scores must be one-dimensional and aligned with labels")
    if not np.isfinite(values).all():
        raise ValueError("calibration scores must contain only finite values")
    max_fpr = _validate_max_fpr(max_fpr)
    clean_count = int(np.count_nonzero(labels == 0))
    contaminated_count = int(np.count_nonzero(labels == 1))
    if not clean_count or not contaminated_count:
        raise ValueError(
            "threshold calibration requires both clean and contaminated examples"
        )

    unique_scores = np.unique(values)
    reject_all_threshold = float(
        np.nextafter(unique_scores[-1], np.float64(np.inf))
    )
    candidates = np.concatenate((
        unique_scores,
        np.asarray([reject_all_threshold], dtype=np.float64),
    ))
    feasible = []
    for threshold in candidates:
        metrics = threshold_metrics(labels, values, float(threshold))
        if metrics["FPR"] <= max_fpr:
            feasible.append((metrics, float(threshold)))

    if not feasible:
        raise RuntimeError("reject-all threshold unexpectedly failed the FPR constraint")
    metrics, threshold = max(
        feasible,
        key=lambda pair: (
            pair[0]["F1"],
            -pair[0]["FPR"],
            pair[1],
        ),
    )
    feasible_positive_predictions = any(
        np.any(values >= candidate)
        for candidate in candidates
        if threshold_metrics(labels, values, float(candidate))["FPR"] <= max_fpr
    )
    fp_count = int(
        np.count_nonzero((labels == 0) & (values >= threshold))
    )
    return {
        "threshold": threshold,
        "calibration_examples": int(labels.size),
        "clean_validation_examples": clean_count,
        "contaminated_validation_examples": contaminated_count,
        "allowed_false_positive_count": int(np.floor(max_fpr * clean_count + 1e-12)),
        "observed_false_positive_count": fp_count,
        "calibration_fpr": float(metrics["FPR"]),
        "calibration_f1": float(metrics["F1"]),
        "constraint_satisfied": bool(metrics["FPR"] <= max_fpr),
        "max_fpr": float(max_fpr),
        "calibration_method": "strict exhaustive unique-score threshold search",
        "candidate_thresholds_evaluated": int(candidates.size),
        "selected_solution_predicts_no_positives": bool(
            not np.any(values >= threshold)
        ),
        "reject_all_is_only_feasible_solution": bool(not feasible_positive_predictions),
    }


def sweep_thresholds(truth, stage_scores, thresholds, max_fpr):
    sweep_rows = []
    calibrated = {}
    val = truth[truth["split"] == "val"].copy()
    y_val = _validate_labels(val["is_contaminated"].to_numpy())
    calibration = {}
    for stage_name in STAGE_NAMES:
        all_scores = np.asarray(stage_scores[stage_name], dtype=np.float64)
        if all_scores.ndim != 1 or len(all_scores) != len(truth):
            raise ValueError(f"{stage_name} scores are not aligned to the truth table")
        scores = all_scores[val.index]
        selected = select_threshold(y_val, scores, max_fpr)
        selected["calibration_method"] = "fixed detector; validation score calibration"
        calibration[stage_name] = selected
        for threshold in thresholds:
            metrics = threshold_metrics(y_val, scores, float(threshold))
            row = {"Stage": stage_name, "Threshold": float(threshold), **metrics}
            sweep_rows.append(row)
        calibrated[stage_name] = float(selected["threshold"])
    result = pd.DataFrame(sweep_rows)
    result.attrs["calibration_details"] = calibration
    return result, calibrated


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
    if (
        isinstance(calibration_folds, (bool, np.bool_))
        or not isinstance(calibration_folds, (int, np.integer))
        or calibration_folds < 2
    ):
        raise ValueError("calibration_folds must be an integer of at least 2")
    max_fpr = _validate_max_fpr(max_fpr)
    X_all = np.column_stack([
        np.asarray(stage_scores[name], dtype=float) for name in STAGE_NAMES
    ])
    if X_all.ndim != 2 or X_all.shape[0] != len(truth):
        raise ValueError("stage scores must be finite arrays aligned with truth")
    if not np.isfinite(X_all).all():
        raise ValueError("stage scores must contain only finite values")
    val = truth[truth["split"] == "val"]
    y_val = _validate_labels(val["is_contaminated"].to_numpy())
    if val.empty:
        raise ValueError("meta-classifier calibration set cannot be empty")
    X_val = X_all[val.index]

    class_counts = np.bincount(y_val, minlength=2)
    if np.any(class_counts == 0):
        raise ValueError(
            "meta-classifier calibration requires both clean and contaminated examples"
        )
    usable_folds = min(calibration_folds, int(class_counts.min()))
    if usable_folds < 2:
        raise ValueError(
            "out-of-fold calibration requires at least two examples per class"
        )

    def make_classifier():
        return Pipeline([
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

    class_counts = np.bincount(y_val, minlength=2)
    oof_probs = np.empty(len(y_val), dtype=float)
    splitter = StratifiedKFold(
        n_splits=usable_folds,
        shuffle=True,
        random_state=42,
    )
    for train_pos, cal_pos in splitter.split(X_val, y_val):
        fold_clf = make_classifier()
        fold_clf.fit(X_val[train_pos], y_val[train_pos])
        oof_probs[cal_pos] = fold_clf.predict_proba(X_val[cal_pos])[:, 1]
    val_probs = oof_probs
    clf = make_classifier()
    clf.fit(X_val, y_val)
    all_probs = clf.predict_proba(X_all)[:, 1]

    calibration = select_threshold(y_val, val_probs, max_fpr)
    calibration["calibration_method"] = (
        "stratified out-of-fold validation predictions "
        f"({usable_folds} folds; requested {calibration_folds})"
    )
    calibration["calibration_folds"] = int(usable_folds)
    calibration["requested_calibration_folds"] = int(calibration_folds)
    calibration["out_of_fold_fpr"] = calibration["calibration_fpr"]
    calibration["out_of_fold_f1"] = calibration["calibration_f1"]
    calibration["calibration_class_counts"] = {
        "clean": int(class_counts[0]),
        "contaminated": int(class_counts[1]),
    }
    clf.calibration_summary = calibration
    clf.calibration_scores_ = val_probs.copy()
    clf.calibration_labels_ = y_val.copy()
    chosen_t = float(calibration["threshold"])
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
    stage_calibration_details=None,
):
    test = truth[truth["split"] == "test"].copy()
    y_test = test["is_contaminated"].to_numpy(dtype=int)
    metrics = {}
    predictions = {}
    norm_scores = {}

    for stage_name in STAGE_NAMES:
        all_scores = np.asarray(stage_scores[stage_name], dtype=float)
        if all_scores.ndim != 1 or len(all_scores) != len(truth):
            raise ValueError(f"{stage_name} scores are not aligned to the truth table")
        scores = all_scores[test.index]
        predicted = (scores >= thresholds[stage_name]).astype(int)
        predictions[stage_name] = predicted
        norm_scores[stage_name] = all_scores / max(thresholds[stage_name], 1e-6)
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
    funnel_test_scores = funnel_scores[test.index]
    funnel_base = threshold_metrics(y_test, funnel_test_scores, 1.0)
    funnel_roc, funnel_pr = auc_scores(y_test, funnel_test_scores)
    funnel_base["ROC-AUC"] = funnel_roc
    funnel_base["PR-AUC"] = funnel_pr
    metrics["Data Funnel (Stage 1 + Stage 2)"] = {
        "metrics": funnel_base,
        "leak_type_recall": _leak_recall_breakdown(test, funnel_pred),
    }
    val = truth[truth["split"] == "val"]
    y_val = _validate_labels(val["is_contaminated"].to_numpy())
    funnel_calibration = select_threshold(
        y_val, funnel_scores[val.index], max_fpr
    )
    funnel_calibration["calibration_method"] = (
        "validation calibration of max(stage1/threshold1, stage2/threshold2)"
    )
    calibrated_funnel_threshold = float(funnel_calibration["threshold"])
    calibrated_funnel_pred = (
        funnel_scores[test.index] >= calibrated_funnel_threshold
    ).astype(int)
    calibrated_funnel_metrics = threshold_metrics(
        y_test, funnel_scores[test.index], calibrated_funnel_threshold
    )
    calibrated_funnel_roc, calibrated_funnel_pr = auc_scores(
        y_test, funnel_scores[test.index]
    )
    calibrated_funnel_metrics["ROC-AUC"] = calibrated_funnel_roc
    calibrated_funnel_metrics["PR-AUC"] = calibrated_funnel_pr
    metrics["Data Funnel (Strictly Calibrated)"] = {
        "metrics": calibrated_funnel_metrics,
        "leak_type_recall": _leak_recall_breakdown(test, calibrated_funnel_pred),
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
    calibration_details = dict(stage_calibration_details or {})
    calibration_details["Data Funnel (Strictly Calibrated)"] = funnel_calibration
    calibration_details["Calibrated Meta-Classifier (Stages 1–4)"] = (
        getattr(meta_clf, "calibration_summary", {})
    )
    test.attrs["calibration_details"] = calibration_details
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
