import json
from pathlib import Path

import pandas as pd


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def write_markdown(path, report):
    lines = [
        "# Benchmark Contamination Audit Report",
        "",
        "## Calibration Thresholds",
        "",
        "| Stage | Optimal threshold |",
        "|---|---:|",
    ]
    for name, threshold in report["thresholds"].items():
        lines.append(f"| {name} | {threshold:.6f} |")

    lines += ["", "## Held-Out Test Metrics", "",
              "| Pipeline | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, record in report["test_evaluation"].items():
        m = record["metrics"]
        lines.append(
            f"| {name} | {m['Precision']:.6f} | {m['Recall']:.6f} | "
            f"{m['F1']:.6f} | {m['FPR']:.6f} | "
            f"{m.get('ROC-AUC', 'N/A') if isinstance(m.get('ROC-AUC'), str) else m.get('ROC-AUC', 0):.6f} | "
            f"{m.get('PR-AUC', 'N/A') if isinstance(m.get('PR-AUC'), str) else m.get('PR-AUC', 0):.6f} |"
        )

    lines += ["", "## Leak-Type Recall Matrix", "",
              "| Pipeline | exact | buried | noisy | paraphrased | clean FPR |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, record in report["test_evaluation"].items():
        matrix = record["leak_type_recall"]
        lines.append(
            f"| {name} | {matrix['exact']:.6f} | {matrix['buried']:.6f} | "
            f"{matrix['noisy']:.6f} | {matrix['paraphrased']:.6f} | "
            f"{matrix['clean']:.6f} |"
        )

    lines += ["", "## LSH Scaling Benchmark", "",
              "| Corpus size | LSH mean ms/query | Brute force ms/query | Candidate reduction |",
              "|---:|---:|---:|---:|"]
    for row in report["lsh_benchmark"]:
        lines.append(
            f"| {row['corpus_size']} | {row['lsh_mean_ms']:.6f} | "
            f"{row['brute_mean_ms']:.6f} | {row['candidate_reduction_ratio']:.6f} |"
        )

    lines += ["", "## Benchmark Accuracy Impact", "",
              "| Model | Raw MMLU | Contaminated subset | Decontaminated clean | Inflation delta |",
              "|---|---:|---:|---:|---:|"]
    for model_name, impact in report["accuracy_impact"].items():
        lines.append(
            f"| {model_name} | {impact['raw_accuracy']:.6f} | "
            f"{impact['contaminated_accuracy']:.6f} | "
            f"{impact['decontaminated_accuracy']:.6f} | "
            f"{impact['inflation_delta']:.6f} |"
        )

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines)+"\n", encoding="utf-8")
