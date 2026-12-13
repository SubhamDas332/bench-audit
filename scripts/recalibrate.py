import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bench_audit.checkpoints import stage_cache_key
from bench_audit.config import AuditConfig
from bench_audit.evaluator import (
    STAGE_NAMES,
    auc_scores,
    fit_meta_classifier,
    select_threshold,
    threshold_metrics,
)


METRIC_NAMES = (
    "Precision",
    "Recall",
    "F1",
    "FPR",
    "Accuracy",
    "ROC-AUC",
    "PR-AUC",
)
BOOTSTRAP_REPLICATES = 2000
CONFIDENCE_LEVEL = 0.95
REPORT_TOLERANCE = 1e-10


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _to_jsonable(value):
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _to_jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _validate_artifacts(run_name, experiment_root, truth_root):
    run_dir = experiment_root / run_name
    report_path = run_dir / "audit_report.json"
    config_path = run_dir / f"audit_final_{run_name}.yaml"
    truth_path = truth_root / f"final_{run_name}" / "ground_truth.jsonl"
    missing = [
        str(path)
        for path in (report_path, config_path, truth_path)
        if not path.is_file()
    ]
    for stage in range(1, 5):
        for suffix in (".npz", ".json"):
            path = run_dir / "scores" / f"stage{stage}{suffix}"
            if not path.is_file():
                missing.append(str(path))
    if missing:
        raise FileNotFoundError(
            "Required recalibration artifacts are missing:\n  " + "\n  ".join(missing)
        )

    report = _read_json(report_path)
    config = AuditConfig.from_yaml(str(config_path))
    config_data = asdict(config)
    if config_data != report.get("configuration"):
        raise ValueError(f"{run_name}: archived configuration does not match run YAML")
    truth = pd.read_json(truth_path, lines=True)
    required = {
        "item_id",
        "split",
        "is_contaminated",
        "leak_type",
        "formatted_text",
    }
    if not required.issubset(truth.columns):
        raise ValueError(f"{run_name}: truth table lacks {sorted(required - set(truth.columns))}")
    if len(truth) != 800:
        raise ValueError(f"{run_name}: expected 800 truth rows, found {len(truth)}")
    if not np.array_equal(truth["item_id"].to_numpy(), np.arange(len(truth))):
        raise ValueError(f"{run_name}: item_id/order does not match checkpoint order")
    if not truth["split"].isin(["val", "test"]).all():
        raise ValueError(f"{run_name}: split labels contain missing or unsupported values")
    labels = truth["is_contaminated"].to_numpy()
    if not np.isin(labels, [0, 1]).all():
        raise ValueError(f"{run_name}: contamination labels must be binary")
    if not {"val", "test"}.issubset(set(truth["split"])):
        raise ValueError(f"{run_name}: both validation and test splits are required")

    scores = {}
    checkpoint_keys = {}
    for index, name in enumerate(STAGE_NAMES, start=1):
        checkpoint = run_dir / "scores" / f"stage{index}.npz"
        metadata = _read_json(checkpoint.with_suffix(".json"))
        expected_key = stage_cache_key(
            f"stage{index}",
            config_data,
            report["corpus_sha256"],
            truth["formatted_text"].tolist(),
        )
        if metadata.get("key") != expected_key:
            raise ValueError(
                f"{run_name} Stage {index}: checkpoint key does not match "
                "config, archived corpus fingerprint and ordered evaluation text"
            )
        with np.load(checkpoint, allow_pickle=False) as arrays:
            if "scores" not in arrays.files:
                raise ValueError(f"{checkpoint}: missing scores array")
            stage_scores = np.asarray(arrays["scores"])
            if stage_scores.shape != (len(truth),):
                raise ValueError(
                    f"{checkpoint}: expected score shape {(len(truth),)}, "
                    f"found {stage_scores.shape}"
                )
            if not np.isfinite(stage_scores).all():
                raise ValueError(f"{checkpoint}: scores contain non-finite values")
            scores[name] = stage_scores.astype(np.float64, copy=False)
            if index == 2:
                if "benchmark" not in arrays.files:
                    raise ValueError(f"{checkpoint}: missing serialized Stage 2 benchmark")
                stage2_benchmark = json.loads(str(arrays["benchmark"].item()))
                archived_benchmark = report.get("lsh_benchmark")
                if archived_benchmark is not None and json.dumps(
                    stage2_benchmark, sort_keys=True
                ) != json.dumps(archived_benchmark, sort_keys=True):
                    raise ValueError(
                        f"{run_name}: Stage 2 benchmark differs between checkpoint "
                        "and archived report"
                    )
            if index == 4:
                for prediction_name in ("base_correct", "lora_correct"):
                    if prediction_name not in arrays.files:
                        raise ValueError(f"{checkpoint}: missing {prediction_name}")
                    prediction = np.asarray(arrays[prediction_name])
                    if prediction.shape != (len(truth),):
                        raise ValueError(
                            f"{checkpoint}: {prediction_name} has shape {prediction.shape}"
                        )
                    if not np.isin(prediction, [0, 1]).all():
                        raise ValueError(f"{checkpoint}: {prediction_name} is not binary")
                    scores[prediction_name] = prediction.astype(np.uint8, copy=False)
        checkpoint_keys[name] = expected_key

    if report.get("corpus_size") != config.num_corpus_docs:
        raise ValueError(f"{run_name}: archived corpus size disagrees with configuration")
    if report.get("evaluation_items") != len(truth):
        raise ValueError(f"{run_name}: archived evaluation count disagrees with truth table")
    recorded_counts = report.get("calibration", {}).get("split_counts")
    actual_counts = truth["split"].value_counts().to_dict()
    if recorded_counts is not None and recorded_counts != actual_counts:
        raise ValueError(f"{run_name}: archived report split counts disagree with truth")
    return {
        "report": report,
        "config": config,
        "config_data": config_data,
        "truth": truth,
        "scores": scores,
        "checkpoint_keys": checkpoint_keys,
        "stage2_benchmark": stage2_benchmark,
        "paths": {
            "report": str(report_path),
            "config": str(config_path),
            "truth": str(truth_path),
            "score_directory": str(run_dir / "scores"),
        },
    }


def _new_classifier():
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


def _historical_meta_scores(truth, stage_scores, max_fpr, folds):
    """Reproduce the archived OOF calibration and its original unsafe fallback."""
    X_all = np.column_stack([stage_scores[name] for name in STAGE_NAMES])
    val = truth[truth["split"] == "val"]
    y_val = val["is_contaminated"].to_numpy(dtype=int)
    X_val = X_all[val.index]
    counts = np.bincount(y_val, minlength=2)
    if np.any(counts == 0):
        raise ValueError("historical meta reproduction needs both validation classes")
    usable_folds = min(folds, int(counts.min()))
    if usable_folds < 2:
        raise ValueError("historical meta reproduction needs two examples per class")
    oof = np.empty(len(y_val), dtype=np.float64)
    splitter = StratifiedKFold(
        n_splits=usable_folds,
        shuffle=True,
        random_state=42,
    )
    for train_pos, calibration_pos in splitter.split(X_val, y_val):
        fold_model = _new_classifier()
        fold_model.fit(X_val[train_pos], y_val[train_pos])
        oof[calibration_pos] = fold_model.predict_proba(X_val[calibration_pos])[:, 1]

    final_model = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=1.0, class_weight="balanced", random_state=42)),
    ])
    final_model.fit(X_val, y_val)
    all_scores = final_model.predict_proba(X_all)[:, 1]

    # Historical code searched only this fixed grid, then fell back to all
    # candidates when the grid contained no threshold satisfying max_fpr.
    candidates = []
    for threshold in np.linspace(0.10, 0.95, 86):
        metrics = threshold_metrics(y_val, oof, float(threshold))
        candidates.append((metrics, float(threshold)))
    eligible = [
        (metrics, threshold)
        for metrics, threshold in candidates
        if metrics["FPR"] <= max_fpr
    ]
    pool = eligible if eligible else candidates
    selected_metrics, selected_threshold = max(
        pool, key=lambda pair: (pair[0]["F1"], -pair[1])
    )
    return all_scores, {
        "threshold": selected_threshold,
        "validation_fpr": selected_metrics["FPR"],
        "validation_f1": selected_metrics["F1"],
        "fallback_used": not bool(eligible),
        "calibration_folds": usable_folds,
        "method": "historical OOF fixed threshold grid with unconstrained fallback",
    }


def _binary_metrics(labels, scores, threshold):
    result = threshold_metrics(labels, scores, threshold)
    roc, pr = auc_scores(labels, scores)
    result["ROC-AUC"] = roc
    result["PR-AUC"] = pr
    return result


def _historical_thresholds(truth, stage_scores, archive_report):
    max_fpr = float(archive_report["configuration"]["max_fpr"])
    grid = np.linspace(
        0.05,
        0.95,
        int(archive_report["configuration"]["threshold_grid_steps"]),
    )
    val = truth[truth["split"] == "val"]
    labels = val["is_contaminated"].to_numpy(dtype=int)
    thresholds = {}
    calibrations = {}
    for name in STAGE_NAMES:
        candidates = []
        for threshold in grid:
            metrics = threshold_metrics(
                labels, stage_scores[name][val.index], float(threshold)
            )
            candidates.append((metrics, float(threshold)))
        eligible = [
            pair for pair in candidates if pair[0]["FPR"] <= max_fpr
        ]
        pool = eligible if eligible else candidates
        selected_metrics, selected = max(
            pool, key=lambda pair: (pair[0]["F1"], -pair[1])
        )
        thresholds[name] = selected
        clean_count = int(np.count_nonzero(labels == 0))
        calibrations[name] = {
            "threshold": selected,
            "validation_fpr": selected_metrics["FPR"],
            "validation_f1": selected_metrics["F1"],
            "allowed_false_positive_count": int(np.floor(max_fpr * clean_count + 1e-12)),
            "observed_false_positive_count": int(
                np.count_nonzero(
                    (labels == 0)
                    & (stage_scores[name][val.index] >= selected)
                )
            ),
            "fallback_used": not bool(eligible),
            "candidate_thresholds_evaluated": int(len(candidates)),
            "method": "historical fixed plotting grid with unconstrained fallback",
        }
    return thresholds, calibrations


def _reproduce_historical(artifacts):
    report = artifacts["report"]
    truth = artifacts["truth"]
    scores = artifacts["scores"]
    maximum_fpr = float(report["configuration"]["max_fpr"])
    stage_thresholds, historical_stage_calibrations = _historical_thresholds(
        truth, scores, report
    )
    historical_report_thresholds = report["thresholds"]
    for name, threshold in stage_thresholds.items():
        if not math.isclose(
            threshold, historical_report_thresholds[name], abs_tol=1e-12
        ):
            raise ValueError(
                f"Historical {name} threshold does not reproduce: "
                f"{threshold} vs {historical_report_thresholds[name]}"
            )

    meta_scores, meta_calibration = _historical_meta_scores(
        truth,
        scores,
        maximum_fpr,
        int(report["configuration"].get("calibration_folds", 5)),
    )
    meta_name = "Calibrated Meta-Classifier (Stages 1–4)"
    archived_meta_threshold = float(historical_report_thresholds[meta_name])
    if not math.isclose(
        meta_calibration["threshold"], archived_meta_threshold, abs_tol=1e-12
    ):
        raise ValueError(
            "Historical meta threshold failed reproduction: "
            f"{meta_calibration['threshold']} vs {archived_meta_threshold}"
        )

    test = truth[truth["split"] == "test"]
    labels = test["is_contaminated"].to_numpy(dtype=int)
    actual_metrics = {}
    prediction_map = {}
    normalized = {}
    for name in STAGE_NAMES:
        test_scores = scores[name][test.index]
        threshold = float(historical_report_thresholds[name])
        actual_metrics[name] = _binary_metrics(labels, test_scores, threshold)
        prediction_map[name] = (test_scores >= threshold).astype(np.uint8)
        normalized[name] = scores[name] / max(threshold, 1e-6)

    funnel_scores = np.maximum(
        normalized[STAGE_NAMES[0]], normalized[STAGE_NAMES[1]]
    )
    funnel_pred = prediction_map[STAGE_NAMES[0]] | prediction_map[STAGE_NAMES[1]]
    funnel_name = "Data Funnel (Stage 1 + Stage 2)"
    funnel_metrics = threshold_metrics(labels, funnel_scores[test.index], 1.0)
    funnel_metrics["ROC-AUC"], funnel_metrics["PR-AUC"] = auc_scores(
        labels, funnel_scores[test.index]
    )
    actual_metrics[funnel_name] = funnel_metrics
    prediction_map[funnel_name] = funnel_pred

    test_meta_scores = meta_scores[test.index]
    threshold = archived_meta_threshold
    actual_metrics[meta_name] = _binary_metrics(labels, test_meta_scores, threshold)
    prediction_map[meta_name] = (test_meta_scores >= threshold).astype(np.uint8)
    archived_metrics = report["test_evaluation"]
    maximum_difference = 0.0
    for name, metrics in actual_metrics.items():
        if name not in archived_metrics:
            raise ValueError(f"Historical report is missing evaluation {name!r}")
        for metric in METRIC_NAMES:
            difference = abs(metrics[metric] - archived_metrics[name]["metrics"][metric])
            maximum_difference = max(maximum_difference, difference)
            if difference > REPORT_TOLERANCE:
                raise ValueError(
                    f"Historical reproduction mismatch for {name} {metric}: "
                    f"{metrics[metric]} vs {archived_metrics[name]['metrics'][metric]}"
                )
    if meta_calibration["fallback_used"] != (
        float(meta_calibration["validation_fpr"]) > maximum_fpr
    ):
        raise ValueError("Historical fallback diagnosis is inconsistent")

    base = scores["base_correct"][test.index].astype(bool)
    lora = scores["lora_correct"][test.index].astype(bool)
    clean = labels == 0
    injected = labels == 1
    keep = prediction_map[meta_name] == 0

    def mean(array, mask):
        return float(array[mask].mean()) if mask.any() else 0.0

    accuracy = {
        "Clean Base Model": {
            "raw_accuracy": mean(base, np.ones(len(base), dtype=bool)),
            "contaminated_accuracy": mean(base, injected),
            "decontaminated_accuracy": mean(base, keep),
            "inflation_delta": mean(base, injected) - mean(base, keep),
        },
        "LoRA-Contaminated Model": {
            "raw_accuracy": mean(lora, np.ones(len(lora), dtype=bool)),
            "contaminated_accuracy": mean(lora, injected),
            "decontaminated_accuracy": mean(lora, keep),
            "inflation_delta": mean(lora, injected) - mean(lora, keep),
        },
    }
    for model, metrics in accuracy.items():
        for key, value in metrics.items():
            difference = abs(value - report["accuracy_impact"][model][key])
            maximum_difference = max(maximum_difference, difference)
            if difference > REPORT_TOLERANCE:
                raise ValueError(
                    f"Historical accuracy reproduction mismatch: {model} {key}"
                )
    return {
        "thresholds": historical_report_thresholds,
        "stage_calibrations": historical_stage_calibrations,
        "meta_scores": meta_scores,
        "meta_calibration": meta_calibration,
        "test_metrics": actual_metrics,
        "test_predictions": prediction_map,
        "accuracy_impact": accuracy,
        "maximum_reported_metric_absolute_difference": maximum_difference,
    }


def _stratified_bootstrap_metrics(
    labels,
    scores,
    threshold,
    *,
    replicates=BOOTSTRAP_REPLICATES,
    seed=42,
):
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    negative = np.flatnonzero(labels == 0)
    positive = np.flatnonzero(labels == 1)
    if not negative.size or not positive.size:
        raise ValueError("test bootstrap requires both classes")
    rng = np.random.default_rng(seed)
    values = {name: np.empty(replicates, dtype=np.float64) for name in METRIC_NAMES}
    for index in range(replicates):
        sample = np.concatenate((
            rng.choice(negative, size=negative.size, replace=True),
            rng.choice(positive, size=positive.size, replace=True),
        ))
        sample_labels = labels[sample]
        sample_scores = scores[sample]
        metrics = _binary_metrics(sample_labels, sample_scores, threshold)
        for metric in METRIC_NAMES:
            values[metric][index] = metrics[metric]
    alpha = 1.0 - CONFIDENCE_LEVEL
    return {
        metric: {
            "lower": float(np.quantile(samples, alpha / 2)),
            "upper": float(np.quantile(samples, 1 - alpha / 2)),
        }
        for metric, samples in values.items()
    }


def _clopper_pearson(successes, trials):
    if trials <= 0:
        raise ValueError("FPR interval requires at least one clean test example")
    alpha = 1.0 - CONFIDENCE_LEVEL
    lower = 0.0 if successes == 0 else float(
        beta.ppf(alpha / 2, successes, trials - successes + 1)
    )
    upper = 1.0 if successes == trials else float(
        beta.ppf(1 - alpha / 2, successes + 1, trials - successes)
    )
    return {"lower": lower, "upper": upper, "method": "exact Clopper-Pearson"}


def _paired_bootstrap_delta(base, lora, mask, *, replicates, seed):
    positions = np.flatnonzero(mask)
    if positions.size == 0:
        raise ValueError("cannot bootstrap an empty accuracy group")
    differences = lora[positions].astype(np.float64) - base[positions].astype(np.float64)
    rng = np.random.default_rng(seed)
    samples = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        draws = rng.integers(0, len(differences), size=len(differences))
        samples[index] = differences[draws].mean()
    return {
        "base_accuracy": float(base[positions].mean()),
        "lora_accuracy": float(lora[positions].mean()),
        "paired_lora_minus_base": float(differences.mean()),
        "paired_change_95_ci": {
            "lower": float(np.quantile(samples, 0.025)),
            "upper": float(np.quantile(samples, 0.975)),
        },
        "n": int(len(positions)),
    }


def _mcnemar_exact(base, lora, mask):
    base = base[mask].astype(bool)
    lora = lora[mask].astype(bool)
    base_only = int(np.count_nonzero(base & ~lora))
    lora_only = int(np.count_nonzero(~base & lora))
    discordant = base_only + lora_only
    p_value = (
        float(binomtest(lora_only, discordant, p=0.5, alternative="two-sided").pvalue)
        if discordant
        else 1.0
    )
    return {
        "base_correct_lora_incorrect": base_only,
        "base_incorrect_lora_correct": lora_only,
        "discordant_pairs": discordant,
        "exact_two_sided_p_value": p_value,
    }


def _paired_accuracy_analysis(truth, base, lora, keep, replicates, seed):
    labels = truth["is_contaminated"].to_numpy(dtype=np.int8)
    test_mask = truth["split"].to_numpy() == "test"
    group_masks = {
        "all_test": test_mask,
        "ground_truth_injected": test_mask & (labels == 1),
        "ground_truth_non_injected": test_mask & (labels == 0),
        "detector_retained": test_mask & keep,
        "detector_removed": test_mask & ~keep,
    }
    groups = {}
    for offset, (name, mask) in enumerate(group_masks.items()):
        if not mask.any():
            continue
        groups[name] = {
            **_paired_bootstrap_delta(
                base, lora, mask, replicates=replicates, seed=seed + offset
            ),
            "mcnemar_exact": _mcnemar_exact(base, lora, mask),
        }

    injected_mask = test_mask & (labels == 1)
    noninjected_mask = test_mask & (labels == 0)
    injected_delta = lora[injected_mask].astype(float) - base[injected_mask].astype(float)
    noninjected_delta = (
        lora[noninjected_mask].astype(float) - base[noninjected_mask].astype(float)
    )
    rng = np.random.default_rng(seed + 100)
    did_samples = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        i_draw = rng.integers(0, len(injected_delta), size=len(injected_delta))
        n_draw = rng.integers(0, len(noninjected_delta), size=len(noninjected_delta))
        did_samples[index] = injected_delta[i_draw].mean() - noninjected_delta[n_draw].mean()
    did = float(injected_delta.mean() - noninjected_delta.mean())
    return {
        "groups": groups,
        "difference_in_differences": {
            "definition": (
                "(LoRA - base paired accuracy change in injected examples) "
                "minus the same change in non-injected examples"
            ),
            "estimate": did,
            "95_ci": {
                "lower": float(np.quantile(did_samples, 0.025)),
                "upper": float(np.quantile(did_samples, 0.975)),
            },
            "bootstrap_unit": "paired evaluation item, resampled within truth group",
        },
    }


def _metrics_with_uncertainty(labels, scores, threshold, replicates, seed):
    metrics = _binary_metrics(labels, scores, threshold)
    predicted = np.asarray(scores) >= threshold
    false_positives = int(np.count_nonzero((labels == 0) & predicted))
    clean_count = int(np.count_nonzero(labels == 0))
    return {
        "point_estimates": metrics,
        "stratified_item_bootstrap_95_ci": _stratified_bootstrap_metrics(
            labels,
            scores,
            threshold,
            replicates=replicates,
            seed=seed,
        ),
        "false_positive_count": false_positives,
        "clean_test_count": clean_count,
        "false_positive_rate_exact_95_ci": _clopper_pearson(
            false_positives, clean_count
        ),
    }


def _make_plot(run_name, asset_dir, validation, corrected, historical):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    asset_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=180)
    names = [
        name
        for name, entry in corrected.items()
        if entry["calibration"].get("threshold") is not None
    ]
    positions = np.arange(len(names))
    old_thresholds = [historical.get(name, {}).get("threshold", np.nan) for name in names]
    new_thresholds = [corrected[name]["calibration"]["threshold"] for name in names]
    axes[0].plot(positions, old_thresholds, "o", label="Historical")
    axes[0].plot(positions, new_thresholds, "x", label="Strict FPR constrained")
    axes[0].set_xticks(positions, labels=names, rotation=35, ha="right")
    axes[0].set_ylabel("Selected threshold")
    axes[0].set_title("Calibration threshold comparison")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    fpr_values = [
        corrected[name]["calibration"]["calibration_fpr"] for name in names
    ]
    axes[1].bar(positions, fpr_values, color="#4477AA")
    axes[1].axhline(
        corrected[names[0]]["calibration"]["max_fpr"],
        color="#CC6677",
        linestyle="--",
        label="Validation FPR limit",
    )
    axes[1].set_xticks(positions, labels=names, rotation=35, ha="right")
    axes[1].set_ylabel("Validation FPR")
    axes[1].set_title("Strict calibration constraint check")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    figure.suptitle(f"{run_name}: validation-only recalibration")
    figure.tight_layout()
    figure.savefig(asset_dir / "recalibration_comparison.png", bbox_inches="tight")
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(8, 5), dpi=180)
    scores = validation["Calibrated Meta-Classifier (Stages 1–4)"]
    labels = validation["labels"]
    ax.hist(scores[labels == 0], bins=25, alpha=0.6, density=True, label="Clean validation")
    ax.hist(scores[labels == 1], bins=25, alpha=0.6, density=True, label="Injected validation")
    threshold = corrected["Calibrated Meta-Classifier (Stages 1–4)"]["calibration"]["threshold"]
    ax.axvline(threshold, linestyle="--", color="black", label=f"Selected threshold {threshold:.8g}")
    ax.set_xlabel("Out-of-fold logistic score")
    ax.set_ylabel("Density")
    ax.set_title(f"{run_name}: meta-classifier OOF validation scores")
    ax.legend()
    ax.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(asset_dir / "meta_oof_validation_scores.png", bbox_inches="tight")
    plt.close(figure)


def _write_markdown(path, result):
    lines = [
        f"# Strict Recalibration — {result['run_name']}",
        "",
        "This report reuses archived continuous stage scores and per-item model correctness arrays. "
        "No corpus, retrieval index, embedding, language model, or adapter was rebuilt.",
        "",
        "## Artifact validation and historical reproduction",
        "",
        f"- Archived report reproduction maximum absolute metric difference: "
        f"{result['historical_reproduction']['maximum_reported_metric_absolute_difference']:.3g}",
        f"- Checkpoint identity validation: {result['artifact_validation']['checkpoint_identity']}",
        f"- Score-to-example ordering: {result['artifact_validation']['ordered_item_validation']}",
        f"- Corpus fingerprint source: {result['artifact_validation']['corpus_fingerprint_source']}",
        f"- Historical meta threshold: {result['historical_reproduction']['meta_calibration']['threshold']:.12g}",
        f"- Historical meta calibration FPR: {result['historical_reproduction']['meta_calibration']['validation_fpr']:.6f}",
        f"- Historical unconstrained fallback used: "
        f"{result['historical_reproduction']['meta_calibration']['fallback_used']}",
        "",
        "## Strict validation calibration",
        "",
        "| Detector | Threshold | Clean val | Injected val | FP allowed | FP observed | Calibration FPR | Calibration F1 | Constraint | Method | Candidates |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for name, entry in result["detectors"].items():
        calibration = entry["calibration"]
        if calibration.get("threshold") is None:
            lines.append(
                f"| {name} | OR baseline | — | — | — | — | — | — | "
                "no independent guarantee | historical OR baseline | — |"
            )
            continue
        lines.append(
            f"| {name} | {calibration['threshold']:.12g} | "
            f"{calibration['clean_validation_examples']} | "
            f"{calibration['contaminated_validation_examples']} | "
            f"{calibration['allowed_false_positive_count']} | "
            f"{calibration['observed_false_positive_count']} | "
            f"{calibration['calibration_fpr']:.6f} | "
            f"{calibration['calibration_f1']:.6f} | "
            f"{calibration['constraint_satisfied']} | "
            f"{calibration['calibration_method']} | "
            f"{calibration['candidate_thresholds_evaluated']} |"
        )
    lines += [
        "",
        "A selected reject-all threshold is explicitly identified in the JSON report. "
        "Threshold selection enumerates each unique finite validation score plus a threshold "
        "strictly above the maximum; decisions use score >= threshold. Tie-breaking is highest "
        "F1, lowest FPR, then highest threshold.",
        "",
        "The configured FPR limit applies to the calibration data only. Held-out test FPR is "
        "measured independently and may exceed the validation limit.",
        "",
        "The original Data Funnel logical-OR result is retained as a historical baseline, "
        "but it has no independent FPR guarantee. A separate continuous funnel score is "
        "calibrated under the same hard validation constraint.",
        "",
        "## Held-out test results",
        "",
        "| Detector | Threshold | Precision | Recall | F1 | Test FPR | ROC-AUC | PR-AUC | FPR exact 95% CI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, entry in result["detectors"].items():
        metrics = entry["test"]["point_estimates"]
        interval = entry["test"]["false_positive_rate_exact_95_ci"]
        threshold = entry["test_threshold"]
        lines.append(
            f"| {name} | {threshold if threshold is None else format(threshold, '.12g')} | "
            f"{metrics['Precision']:.4f} | {metrics['Recall']:.4f} | "
            f"{metrics['F1']:.4f} | {metrics['FPR']:.4f} | "
            f"{metrics['ROC-AUC']:.4f} | {metrics['PR-AUC']:.4f} | "
            f"[{interval['lower']:.4f}, {interval['upper']:.4f}] |"
        )
    lines += [
        "",
        "Bootstrap intervals in the JSON report are stratified item-level 95% intervals "
        "conditional on this one run/seed; they are not between-seed uncertainty estimates.",
        "",
        "## Per-item model accuracy after corrected filtering",
        "",
        "| Test group | N | Base accuracy | LoRA accuracy | Paired LoRA−base change | 95% CI | Exact McNemar p |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for group, values in result["paired_accuracy"]["groups"].items():
        interval = values["paired_change_95_ci"]
        lines.append(
            f"| {group} | {values['n']} | {values['base_accuracy']:.4f} | "
            f"{values['lora_accuracy']:.4f} | {values['paired_lora_minus_base']:.4f} | "
            f"[{interval['lower']:.4f}, {interval['upper']:.4f}] | "
            f"{values['mcnemar_exact']['exact_two_sided_p_value']:.6g} |"
        )
    residual = result["filtering"]
    lines += [
        "",
        f"- Contaminated items retained after filtering: {residual['contaminated_items_retained']} / {residual['contaminated_test_items']} "
        f"({residual['contaminated_retention_rate']:.4f})",
        f"- Contamination prevalence among retained evaluation items: {residual['contamination_prevalence_among_retained']:.4f}",
        f"- Clean evaluation items retained: {residual['clean_items_retained']} / {residual['clean_test_items']} "
        f"({residual['clean_retention_rate']:.4f})",
        f"- Difference-in-differences estimate (paired LoRA−base change, injected minus clean): "
        f"{result['paired_accuracy']['difference_in_differences']['estimate']:.4f}, "
        f"95% CI [{result['paired_accuracy']['difference_in_differences']['95_ci']['lower']:.4f}, "
        f"{result['paired_accuracy']['difference_in_differences']['95_ci']['upper']:.4f}]",
        "",
        "The archived experiment contains one evaluation sample at seed 42. The bootstrap "
        "quantifies uncertainty across evaluation items only; no multi-seed confidence interval "
        "is implied.",
        "",
        "## Original versus corrected meta-classifier",
        "",
        "| Method | Threshold | Validation FPR | Test F1 | Test FPR |",
        "|---|---:|---:|---:|---:|",
    ]
    historical = result["historical_reproduction"]
    old_test = historical["test_metrics"]["Calibrated Meta-Classifier (Stages 1–4)"]
    lines.append(
        f"| Historical fixed-grid method with unconstrained fallback | "
        f"{historical['meta_calibration']['threshold']:.12g} | "
        f"{historical['meta_calibration']['validation_fpr']:.4f} | "
        f"{old_test['F1']:.4f} | {old_test['FPR']:.4f} |"
    )
    corrected = result["detectors"]["Calibrated Meta-Classifier (Stages 1–4)"]
    new_test = corrected["test"]["point_estimates"]
    lines.append(
        f"| Strict exhaustive unique-score calibration | "
        f"{corrected['calibration']['threshold']:.12g} | "
        f"{corrected['calibration']['calibration_fpr']:.4f} | "
        f"{new_test['F1']:.4f} | {new_test['FPR']:.4f} |"
    )
    lines += [
        "",
        "## Original versus corrected detector thresholds",
        "",
        "| Detector | Historical threshold | Historical validation FPR | Historical fallback | Corrected threshold | Corrected validation FPR | Corrected test FPR |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for name in STAGE_NAMES:
        old = historical["stage_calibrations"][name]
        new = result["detectors"][name]
        lines.append(
            f"| {name} | {old['threshold']:.12g} | {old['validation_fpr']:.4f} | "
            f"{old['fallback_used']} | {new['calibration']['threshold']:.12g} | "
            f"{new['calibration']['calibration_fpr']:.4f} | "
            f"{new['test']['point_estimates']['FPR']:.4f} |"
        )
    lines.append(
        f"| Calibrated Meta-Classifier (Stages 1–4) | "
        f"{historical['meta_calibration']['threshold']:.12g} | "
        f"{historical['meta_calibration']['validation_fpr']:.4f} | "
        f"{historical['meta_calibration']['fallback_used']} | "
        f"{corrected['calibration']['threshold']:.12g} | "
        f"{corrected['calibration']['calibration_fpr']:.4f} | "
        f"{new_test['FPR']:.4f} |"
    )
    funnel = result["detectors"]["Data Funnel (Strictly Calibrated)"]
    lines.append(
        f"| Data Funnel (Strictly Calibrated) | — | — | — | "
        f"{funnel['calibration']['threshold']:.12g} | "
        f"{funnel['calibration']['calibration_fpr']:.4f} | "
        f"{funnel['test']['point_estimates']['FPR']:.4f} |"
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def recalibrate_run(
    run_name,
    *,
    experiment_root=ROOT / "experiments" / "final_csr",
    truth_root=ROOT / "reports",
    report_root=ROOT / "reports",
    asset_root=ROOT / "assets",
    bootstrap_replicates=BOOTSTRAP_REPLICATES,
):
    artifacts = _validate_artifacts(run_name, experiment_root, truth_root)
    truth = artifacts["truth"]
    report = artifacts["report"]
    scores = artifacts["scores"]
    historical = _reproduce_historical(artifacts)
    config = artifacts["config"]
    max_fpr = float(config.max_fpr)
    val = truth[truth["split"] == "val"]
    test = truth[truth["split"] == "test"]
    val_labels = val["is_contaminated"].to_numpy(dtype=np.int8)
    test_labels = test["is_contaminated"].to_numpy(dtype=np.int8)

    original_stage_thresholds = {
        name: float(report["thresholds"][name]) for name in STAGE_NAMES
    }
    meta_model, meta_threshold, meta_test_scores = fit_meta_classifier(
        truth,
        {name: scores[name] for name in STAGE_NAMES},
        original_stage_thresholds,
        max_fpr=max_fpr,
        calibration_folds=int(config.calibration_folds),
    )
    oof_meta = meta_model.calibration_scores_
    folds = int(meta_model.calibration_summary["calibration_folds"])
    meta_calibration = select_threshold(val_labels, oof_meta, max_fpr)
    meta_calibration["calibration_folds"] = folds
    meta_calibration["requested_calibration_folds"] = int(config.calibration_folds)
    meta_calibration["calibration_method"] = (
        f"stratified out-of-fold validation predictions ({folds} folds; seed 42)"
    )
    if not math.isclose(meta_threshold, meta_calibration["threshold"], abs_tol=1e-12):
        raise ValueError("Meta OOF threshold differs between calibration implementations")

    calibration_records = {}
    detector_scores = {}
    for name in STAGE_NAMES:
        selected = select_threshold(val_labels, scores[name][val.index], max_fpr)
        selected["calibration_method"] = (
            "fixed detector continuous scores; direct validation calibration"
        )
        calibration_records[name] = selected
        detector_scores[name] = scores[name]
    calibration_records["Calibrated Meta-Classifier (Stages 1–4)"] = meta_calibration
    detector_scores["Calibrated Meta-Classifier (Stages 1–4)"] = meta_test_scores

    stage1_threshold = calibration_records[STAGE_NAMES[0]]["threshold"]
    stage2_threshold = calibration_records[STAGE_NAMES[1]]["threshold"]
    normalized_stage1 = scores[STAGE_NAMES[0]] / max(stage1_threshold, 1e-6)
    normalized_stage2 = scores[STAGE_NAMES[1]] / max(stage2_threshold, 1e-6)
    funnel_scores = np.maximum(normalized_stage1, normalized_stage2)
    funnel_calibration = select_threshold(
        val_labels, funnel_scores[val.index], max_fpr
    )
    funnel_calibration["calibration_method"] = (
        "direct validation calibration of max(stage1/strict_threshold1, "
        "stage2/strict_threshold2)"
    )
    funnel_name = "Data Funnel (Strictly Calibrated)"
    calibration_records[funnel_name] = funnel_calibration
    detector_scores[funnel_name] = funnel_scores

    historical_or_name = "Data Funnel (Historical OR baseline)"
    historical_or_pred = (
        (scores[STAGE_NAMES[0]][test.index] >= original_stage_thresholds[STAGE_NAMES[0]])
        | (scores[STAGE_NAMES[1]][test.index] >= original_stage_thresholds[STAGE_NAMES[1]])
    ).astype(np.uint8)
    historical_or_scores = np.maximum(
        scores[STAGE_NAMES[0]] / max(original_stage_thresholds[STAGE_NAMES[0]], 1e-6),
        scores[STAGE_NAMES[1]] / max(original_stage_thresholds[STAGE_NAMES[1]], 1e-6),
    )
    historical_or_metrics = _binary_metrics(
        test_labels, historical_or_scores[test.index], 1.0
    )
    historical_or_fpr_fp = int(
        np.count_nonzero((test_labels == 0) & (historical_or_pred == 1))
    )
    historical_or_metrics["FPR"] = historical_or_fpr_fp / int(
        np.count_nonzero(test_labels == 0)
    )
    calibrated_detector_names = [
        *STAGE_NAMES,
        "Calibrated Meta-Classifier (Stages 1–4)",
        funnel_name,
    ]
    detector_results = {}
    for offset, name in enumerate(calibrated_detector_names):
        calibration = calibration_records[name]
        test_scores = detector_scores[name][test.index]
        detector_results[name] = {
            "calibration": calibration,
            "test": _metrics_with_uncertainty(
                test_labels,
                test_scores,
                calibration["threshold"],
                bootstrap_replicates,
                seed=42 + offset,
            ),
            "test_threshold": float(calibration["threshold"]),
        }
    detector_results[historical_or_name] = {
        "calibration": {
            "threshold": None,
            "calibration_method": (
                "historical logical OR of individually calibrated stages; "
                "not independently constrained"
            ),
            "independent_fpr_guarantee": False,
        },
        "test": {
            "point_estimates": historical_or_metrics,
            "false_positive_count": historical_or_fpr_fp,
            "clean_test_count": int(np.count_nonzero(test_labels == 0)),
            "false_positive_rate_exact_95_ci": _clopper_pearson(
                historical_or_fpr_fp, int(np.count_nonzero(test_labels == 0))
            ),
            "stratified_item_bootstrap_95_ci": _stratified_bootstrap_metrics(
                test_labels,
                historical_or_scores[test.index],
                1.0,
                replicates=bootstrap_replicates,
                seed=49,
            ),
        },
        "test_threshold": 1.0,
    }

    base = scores["base_correct"][test.index].astype(np.uint8)
    lora = scores["lora_correct"][test.index].astype(np.uint8)
    meta_threshold_value = calibration_records[
        "Calibrated Meta-Classifier (Stages 1–4)"
    ]["threshold"]
    keep_local = (
        detector_scores["Calibrated Meta-Classifier (Stages 1–4)"][test.index]
        < meta_threshold_value
    )
    positive = test_labels == 1
    clean = test_labels == 0
    clean_count = int(clean.sum())
    positive_count = int(positive.sum())
    residual_positive_count = int(np.count_nonzero(positive & keep_local))
    clean_kept_count = int(np.count_nonzero(clean & keep_local))
    kept_count = int(keep_local.sum())
    filtering = {
        "contaminated_test_items": positive_count,
        "contaminated_items_retained": residual_positive_count,
        "contaminated_retention_rate": (
            residual_positive_count / positive_count if positive_count else 0.0
        ),
        "contamination_removal_recall": (
            1.0 - residual_positive_count / positive_count if positive_count else 0.0
        ),
        "clean_test_items": clean_count,
        "clean_items_retained": clean_kept_count,
        "clean_retention_rate": clean_kept_count / clean_count if clean_count else 0.0,
        "clean_false_positive_rate": (
            1.0 - clean_kept_count / clean_count if clean_count else 0.0
        ),
        "retained_test_items": kept_count,
        "contamination_prevalence_among_retained": (
            residual_positive_count / kept_count if kept_count else 0.0
        ),
        "base_accuracy_raw": float(base.mean()),
        "lora_accuracy_raw": float(lora.mean()),
        "base_accuracy_filtered": float(base[keep_local].mean()) if kept_count else None,
        "lora_accuracy_filtered": float(lora[keep_local].mean()) if kept_count else None,
        "base_accuracy_injected": float(base[positive].mean()) if positive_count else None,
        "lora_accuracy_injected": float(lora[positive].mean()) if positive_count else None,
        "base_accuracy_non_injected": float(base[clean].mean()) if clean_count else None,
        "lora_accuracy_non_injected": float(lora[clean].mean()) if clean_count else None,
    }
    whole_keep = np.ones(len(truth), dtype=bool)
    whole_keep[test.index] = keep_local
    paired_accuracy = _paired_accuracy_analysis(
        truth,
        scores["base_correct"],
        scores["lora_correct"],
        whole_keep,
        bootstrap_replicates,
        seed=1042,
    )

    comparison = {}
    for name in calibrated_detector_names:
        old_threshold = (
            historical["thresholds"].get(name)
            if name in historical["thresholds"]
            else None
        )
        old_metrics = historical["test_metrics"].get(name)
        comparison[name] = {
            "historical_threshold": old_threshold,
            "corrected_threshold": calibration_records[name]["threshold"],
            "historical_test_metrics": old_metrics,
            "corrected_test_metrics": detector_results[name]["test"]["point_estimates"],
        }
    comparison["historical_data_funnel_or"] = {
        "historical_metrics": historical["test_metrics"]["Data Funnel (Stage 1 + Stage 2)"],
        "reproduced_baseline_metrics": historical_or_metrics,
    }

    output_dir = Path(report_root) / f"recalibrated_{run_name}"
    asset_dir = Path(asset_root) / f"recalibrated_{run_name}"
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "run_name": run_name,
        "configuration": artifacts["config_data"],
        "seed": int(config.seed),
        "corpus_size": int(config.num_corpus_docs),
        "corpus_sha256": report["corpus_sha256"],
        "evaluation_items": int(len(truth)),
        "artifact_validation": {
            "checkpoint_identity": (
                "all four metadata keys match stage, archived config, corpus SHA-256, "
                "and fingerprint of ordered formatted evaluation texts"
            ),
            "ordered_item_validation": (
                "truth item_id is exactly 0..799; checkpoint arrays each have shape (800,)"
            ),
            "corpus_fingerprint_source": (
                "archived run report; raw corpus is not present locally, so the corpus "
                "fingerprint could not be recomputed from source documents"
            ),
            "checkpoint_keys": artifacts["checkpoint_keys"],
            "input_paths": artifacts["paths"],
            "stage2_benchmark_measurements": artifacts["stage2_benchmark"],
        },
        "historical_reproduction": historical,
        "calibration_method": {
            "objective": "maximize validation F1 subject to validation FPR <= configured max_fpr",
            "threshold_rule": "score >= threshold",
            "candidate_thresholds": (
                "all unique finite validation scores plus np.nextafter(max_score, +inf)"
            ),
            "tie_breaking": "highest F1, then lowest FPR, then highest threshold",
            "meta_validation_predictions": (
                f"StratifiedKFold out-of-fold predictions, {folds} folds, random_state=42"
            ),
            "test_labels_used_for_selection": False,
            "bootstrap_uncertainty": (
                f"{bootstrap_replicates} stratified held-out-item bootstrap replicates, "
                "conditional on this experiment seed"
            ),
            "seed_level_uncertainty": (
                "not estimated; only seed 42 artifacts were supplied"
            ),
        },
        "detectors": detector_results,
        "filtering": filtering,
        "paired_accuracy": paired_accuracy,
        "historical_vs_corrected": comparison,
        "calibration_details": calibration_records,
        "original_report_reproduction_max_abs_diff": (
            historical["maximum_reported_metric_absolute_difference"]
        ),
    }
    _make_plot(
        run_name,
        asset_dir,
        {
            "Calibrated Meta-Classifier (Stages 1–4)": oof_meta,
            "labels": val_labels,
        },
        detector_results,
        {
            name: {"threshold": value}
            for name, value in historical["thresholds"].items()
        } | {
            "Calibrated Meta-Classifier (Stages 1–4)": {
                "threshold": historical["meta_calibration"]["threshold"]
            }
        },
    )
    (output_dir / "recalibration_report.json").write_text(
        json.dumps(_to_jsonable(result), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_markdown(output_dir / "recalibration_report.md", result)

    grid_rows = []
    plotting_grid = np.linspace(0.05, 0.95, config.threshold_grid_steps)
    for name in STAGE_NAMES:
        stage_val = scores[name][val.index]
        for threshold in plotting_grid:
            grid_rows.append({
                "detector": name,
                "threshold": float(threshold),
                **threshold_metrics(val_labels, stage_val, float(threshold)),
            })
    for name, val_scores in (
        ("Calibrated Meta-Classifier (Stages 1–4)", oof_meta),
        (funnel_name, funnel_scores[val.index]),
    ):
        for threshold in plotting_grid:
            grid_rows.append({
                "detector": name,
                "threshold": float(threshold),
                **threshold_metrics(val_labels, val_scores, float(threshold)),
            })
    pd.DataFrame(grid_rows).to_csv(output_dir / "validation_threshold_grid.csv", index=False)
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Strict CPU-only recalibration from saved stage scores"
    )
    parser.add_argument("--run", choices=("8k", "100k", "both"), default="both")
    parser.add_argument(
        "--experiment-root",
        type=Path,
        default=ROOT / "experiments" / "final_csr",
    )
    parser.add_argument("--truth-root", type=Path, default=ROOT / "reports")
    parser.add_argument("--report-root", type=Path, default=ROOT / "reports")
    parser.add_argument("--asset-root", type=Path, default=ROOT / "assets")
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=BOOTSTRAP_REPLICATES,
    )
    args = parser.parse_args()
    if args.bootstrap_replicates < 100:
        parser.error("--bootstrap-replicates must be at least 100")
    runs = ("8k", "100k") if args.run == "both" else (args.run,)
    for run_name in runs:
        result = recalibrate_run(
            run_name,
            experiment_root=args.experiment_root,
            truth_root=args.truth_root,
            report_root=args.report_root,
            asset_root=args.asset_root,
            bootstrap_replicates=args.bootstrap_replicates,
        )
        print(
            f"{run_name}: historical report reproduced within "
            f"{result['original_report_reproduction_max_abs_diff']:.3g}; "
            f"corrected report: "
            f"{args.report_root / f'recalibrated_{run_name}' / 'recalibration_report.md'}"
        )


if __name__ == "__main__":
    main()
