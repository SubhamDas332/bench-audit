import json
from pathlib import Path


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def write_audit_artifacts(reports_dir, test_truth, stage_scores):
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    flagged_path = reports_dir / "flagged_matches.jsonl"
    clean_path = reports_dir / "decontaminated_eval.jsonl"

    with open(flagged_path, "w", encoding="utf-8") as f_flag, open(clean_path, "w", encoding="utf-8") as f_clean:
        for idx, row in test_truth.iterrows():
            record = {
                "index": int(idx),
                "subject": str(row.get("subject", "")),
                "leak_type": str(row["leak_type"]),
                "is_contaminated": int(row["is_contaminated"]),
                "meta_probability": round(float(row["meta_probability"]), 4),
                "stage_scores": {
                    stage: round(float(scores[idx]), 4)
                    for stage, scores in stage_scores.items()
                },
                "formatted_text": str(row["formatted_text"]),
            }
            if int(row["meta_pred"]) == 1:
                f_flag.write(json.dumps(record, ensure_ascii=False) + "\n")
            else:
                f_clean.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_markdown(path, report):
    lines = [
        "# Benchmark Contamination Audit Report",
        "",
        "## Run Configuration",
        "",
        f"- Corpus documents: {report['corpus_size']}",
        f"- Evaluation items: {report['evaluation_items']}",
        f"- Random seed: {report['seed']}",
        f"- Corpus SHA-256: `{report['corpus_sha256']}`",
        "",
        "```yaml",
        *[f"{key}: {value}" for key, value in report["configuration"].items()],
        "```",
        "",
    ]
    if "calibration" in report:
        calibration = report["calibration"]
        lines += [
            "## Calibration and Split Isolation",
            "",
            f"- Split counts: {calibration.get('split_counts', {})}",
            f"- Calibration examples: {calibration.get('calibration_examples', 'N/A')}",
            f"- Calibration folds: {calibration.get('calibration_folds', 'N/A')}",
            f"- Validation FPR constraint: {calibration.get('test_fpr_constraint', 0.025):.4f}",
            f"- Out-of-fold threshold: {calibration.get('out_of_fold_threshold', 'N/A')}",
            f"- Out-of-fold FPR: {calibration.get('out_of_fold_fpr', 'N/A')}",
            f"- Method: {calibration.get('calibration_method', '')}",
            "",
        ]
        coefficients = calibration.get("coefficients")
        if coefficients:
            lines += [
                "| Meta-classifier feature | Logistic coefficient |",
                "|---|---:|",
            ]
            for name, coefficient in coefficients.items():
                lines.append(f"| {name} | {coefficient:.6f} |")
            lines.append("")
    lines += [
        "## Calibration Thresholds",
        "",
        "| Stage | Optimal threshold |",
        "|---|---:|",
    ]
    for name, threshold in report["thresholds"].items():
        lines.append(f"| {name} | {threshold:.4f} |")

    detector_calibrations = report.get("calibration", {}).get("detectors", {})
    if detector_calibrations:
        lines += [
            "",
            "## Calibration Constraint Details",
            "",
            "| Detector | Threshold | Clean validation | Contaminated validation | Allowed FP | Observed FP | Validation FPR | Validation F1 | Constraint satisfied | Method | Candidates |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|",
        ]
        for name, details in detector_calibrations.items():
            if details.get("threshold") is None:
                lines.append(
                    f"| {name} | OR baseline | — | — | — | — | — | — | "
                    "no independent guarantee | historical OR baseline | — |"
                )
                continue
            lines.append(
                f"| {name} | {details['threshold']:.12g} | "
                f"{details['clean_validation_examples']} | "
                f"{details['contaminated_validation_examples']} | "
                f"{details['allowed_false_positive_count']} | "
                f"{details['observed_false_positive_count']} | "
                f"{details['calibration_fpr']:.6f} | "
                f"{details['calibration_f1']:.6f} | "
                f"{details['constraint_satisfied']} | "
                f"{details['calibration_method']} | "
                f"{details['candidate_thresholds_evaluated']} |"
            )

    lines += [
        "",
        "## Held-Out Test Metrics",
        "",
        "| Pipeline | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, record in report["test_evaluation"].items():
        m = record["metrics"]
        lines.append(
            f"| {name} | {m['Precision']:.4f} | {m['Recall']:.4f} | "
            f"{m['F1']:.4f} | {m['FPR']:.4f} | "
            f"{m['ROC-AUC']:.4f} | {m['PR-AUC']:.4f} |"
        )

    lines += [
        "",
        "## Leak-Type Recall Matrix",
        "",
        "| Pipeline | exact | buried | noisy | paraphrased | clean FPR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, record in report["test_evaluation"].items():
        matrix = record["leak_type_recall"]
        lines.append(
            f"| {name} | {matrix['exact']:.4f} | {matrix['buried']:.4f} | "
            f"{matrix['noisy']:.4f} | {matrix['paraphrased']:.4f} | "
            f"{matrix['clean']:.4f} |"
        )

    if "error_analysis" in report:
        error = report["error_analysis"]
        lines += [
            "",
            "## Error Analysis",
            "",
            f"- False positives: {error.get('false_positives', 0)}",
            f"- False negatives: {error.get('false_negatives', 0)}",
            "",
            "### False Positives by Subject",
            "",
            "| Subject | Count |",
            "|---|---:|",
        ]
        for subject, count in error.get("false_positives_by_subject", {}).items():
            lines.append(f"| {subject} | {count} |")
        lines += [
            "",
            "### False Negatives by Subject",
            "",
            "| Subject | Count |",
            "|---|---:|",
        ]
        for subject, count in error.get("false_negatives_by_subject", {}).items():
            lines.append(f"| {subject} | {count} |")

    lines += [
        "",
        "## LSH Scaling Benchmark",
        "",
        "| Corpus docs | Windows | LSH build (s) | Brute build (s) | LSH mean/median/p95 ms | Brute mean/median/p95 ms | LSH QPS | Candidate reduction | Mean unique candidates | Empty candidate rate | Full retrieval recall | LSH-bucket recall | Peak RSS (GiB) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["lsh_benchmark"]:
        lines.append(
            f"| {row['corpus_size']} | {row['num_windows']} | "
            f"{row['index_build_seconds']:.2f} | "
            f"{row.get('brute_index_build_seconds', 0.0):.2f} | "
            f"{row['lsh_mean_ms']:.4f}/{row.get('lsh_median_ms', 0.0):.4f}/{row.get('lsh_p95_ms', 0.0):.4f} | "
            f"{row['brute_mean_ms']:.4f}/{row.get('brute_median_ms', 0.0):.4f}/{row.get('brute_p95_ms', 0.0):.4f} | "
            f"{row.get('lsh_qps', 0.0):.2f} | {row['candidate_reduction_ratio']:.6f} | "
            f"{row.get('unique_candidates_mean', 0.0):.1f} | "
            f"{row.get('empty_candidate_rate', 0.0):.6f} | "
            f"{row['retrieval_recall']:.6f} | {row['lsh_bucket_recall']:.6f} | "
            f"{row['peak_ram_gib']:.2f} |"
        )

    lines += [
        "",
        "## Benchmark Accuracy Impact",
        "",
        "| Model | Raw MMLU | Contaminated subset | Decontaminated clean | Inflation delta |",
        "|---|---:|---:|---:|---:|",
    ]
    for model_name, impact in report["accuracy_impact"].items():
        lines.append(
            f"| {model_name} | {impact['raw_accuracy']:.4f} | "
            f"{impact['contaminated_accuracy']:.4f} | "
            f"{impact['decontaminated_accuracy']:.4f} | "
            f"{impact['inflation_delta']:.4f} |"
        )

    resources = report["resource_measurements"]
    lines += [
        "",
        "## Resource Measurements",
        "",
        f"- Peak process RSS: {resources['peak_process_rss_gib']:.2f} GiB",
        f"- Final RSS: {resources['final_rss_gib']:.2f} GiB",
        f"- Total elapsed: {resources['total_elapsed_seconds']:.1f} seconds",
        "",
        "| Stage | Elapsed (s) |",
        "|---|---:|",
    ]
    for stage_name, measurement in resources["stages"].items():
        lines.append(
            f"| {stage_name} | {measurement.get('elapsed_seconds', 0.0):.2f} |"
        )

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
