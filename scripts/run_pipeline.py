import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bench_audit.config import AuditConfig


def run(config_path: str):
    import numpy as np
    import pandas as pd
    import torch

    from bench_audit.dataset_builder import build_real_datasets
    from bench_audit.stage1_ngram import ExactNgramDetector
    from bench_audit.stage2_minhash_lsh import SlidingMinHashLSH, benchmark_lsh_vs_bruteforce
    from bench_audit.stage3_embeddings import DenseEmbeddingDetector
    from bench_audit.stage4_probing import ModelBehavioralProber
    from bench_audit.evaluator import STAGE_NAMES, sweep_thresholds, evaluate_on_test
    from bench_audit.plotting import plot_threshold_sweep, plot_lsh_scaling, plot_leak_heatmap
    from bench_audit.report import write_json, write_markdown

    cfg = AuditConfig.from_yaml(config_path)
    logging.info("Loaded configuration from %s", config_path)
    reports = ROOT/"reports"
    assets = ROOT/"assets"
    reports.mkdir(exist_ok=True)
    assets.mkdir(exist_ok=True)

    start = time.time()
    corpus, truth = build_real_datasets(cfg, str(reports))
    logging.info("Real data loaded: %d corpus docs, %d MMLU items (%.1fs)",
                 len(corpus), len(truth), time.time()-start)

    start = time.time()
    stage1 = ExactNgramDetector(cfg.stage1_ngram_n).fit(corpus)
    stage1_scores = stage1.score_batch(truth["formatted_text"].tolist())
    logging.info("Stage 1 exact n-gram complete (%.1fs)", time.time()-start)

    start = time.time()
    stage2 = SlidingMinHashLSH(
        shingle_n=cfg.stage2_shingle_n,
        num_perm=cfg.stage2_num_perm,
        bands=cfg.stage2_bands,
        window_words=cfg.window_words,
        window_stride=cfg.window_stride,
        seed=cfg.seed,
    ).fit(corpus)
    stage2_scores = stage2.score_batch(truth["formatted_text"].tolist())
    logging.info("Stage 2 sliding MinHash-LSH complete (%.1fs)", time.time()-start)

    start = time.time()
    stage3 = DenseEmbeddingDetector(
        cfg.stage3_embed_model, cfg.window_words, cfg.window_stride
    ).fit(corpus)
    stage3_scores = stage3.score_batch(truth["formatted_text"].tolist())
    logging.info("Stage 3 dense embeddings complete (%.1fs)", time.time()-start)

    start = time.time()
    prober = ModelBehavioralProber(
        cfg.stage4_llm_model,
        simulate_contamination=cfg.simulate_lora_contamination,
        max_train_items=cfg.leaks_per_type*4,
    ).load()
    contaminated_rows = truth[truth["is_contaminated"] == 1].to_dict("records")
    contaminated_model = prober.fine_tune_lora(contaminated_rows)
    stage4_scores, _ = prober.score_rows(truth.to_dict("records"))
    logging.info("Stage 4 behavioral probing complete (%.1fs)", time.time()-start)

    stage_scores = {
        "Stage 1: Exact N-gram": stage1_scores,
        "Stage 2: MinHash-LSH": stage2_scores,
        "Stage 3: Dense Embeddings": stage3_scores,
        "Stage 4: Behavioral Probing": stage4_scores,
    }
    thresholds_grid = np.linspace(0.05, 0.95, cfg.threshold_grid_steps)
    sweep, calibrated = sweep_thresholds(truth, stage_scores, thresholds_grid, cfg.max_fpr)
    sweep.to_csv(reports/"threshold_sweep.csv", index=False)
    test_evaluation, test_truth = evaluate_on_test(truth, stage_scores, calibrated)

    start = time.time()
    lsh_benchmark = benchmark_lsh_vs_bruteforce(
        corpus, truth["formatted_text"].tolist(), sizes=[1000,2000,4000,8000]
    )
    logging.info("LSH scaling benchmark complete (%.1fs)", time.time()-start)

    test_rows = test_truth.to_dict("records")
    base_acc = prober.evaluate_mmlu_accuracy(test_rows, prober.model)
    contaminated_acc = prober.evaluate_mmlu_accuracy(test_rows, contaminated_model)
    test_contaminated = test_truth[test_truth["is_contaminated"] == 1]
    base_contaminated_acc = prober.evaluate_mmlu_accuracy(test_contaminated.to_dict("records"), prober.model)
    lora_contaminated_acc = prober.evaluate_mmlu_accuracy(test_contaminated.to_dict("records"), contaminated_model)

    hybrid_pred = np.zeros(len(test_truth), dtype=int)
    for stage_name in STAGE_NAMES:
        scores = stage_scores[stage_name][test_truth.index.to_numpy()]
        hybrid_pred |= (scores >= calibrated[stage_name]).astype(int)
    keep = hybrid_pred == 0
    base_decontaminated_acc = prober.evaluate_mmlu_accuracy(test_truth.iloc[np.flatnonzero(keep)].to_dict("records"), prober.model)
    lora_decontaminated_acc = prober.evaluate_mmlu_accuracy(test_truth.iloc[np.flatnonzero(keep)].to_dict("records"), contaminated_model)

    accuracy_impact = {
        "Clean Base Model": {
            "raw_accuracy": float(base_acc),
            "contaminated_accuracy": float(base_contaminated_acc),
            "decontaminated_accuracy": float(base_decontaminated_acc),
            "inflation_delta": float(base_contaminated_acc-base_decontaminated_acc),
        },
        "LoRA-Contaminated Model": {
            "raw_accuracy": float(contaminated_acc),
            "contaminated_accuracy": float(lora_contaminated_acc),
            "decontaminated_accuracy": float(lora_decontaminated_acc),
            "inflation_delta": float(lora_contaminated_acc-lora_decontaminated_acc),
        },
    }

    report_payload = {
        "hardware": {
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_dtype": "bfloat16" if torch.cuda.is_available() else "float32",
        },
        "thresholds": calibrated,
        "test_evaluation": test_evaluation,
        "lsh_benchmark": lsh_benchmark,
        "accuracy_impact": accuracy_impact,
        "threshold_sweep": sweep.to_dict(orient="records"),
    }
    write_json(reports/"audit_report.json", report_payload)
    write_markdown(reports/"audit_report.md", report_payload)

    plot_threshold_sweep(sweep, calibrated, str(assets))
    plot_lsh_scaling(lsh_benchmark, str(assets))
    plot_leak_heatmap(test_evaluation, str(assets))
    logging.info("Audit complete. Reports: %s; assets: %s", reports, assets)


def main():
    parser = argparse.ArgumentParser(description="Run bench-audit contamination pipeline")
    parser.add_argument("--config", default="configs/audit.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.config)


if __name__ == "__main__":
    main()
