import argparse
import gc
import json
import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bench_audit.checkpoints import (
    load_array_checkpoint,
    save_array_checkpoint,
    stage_cache_key,
)
from bench_audit.config import AuditConfig

LOGGER = logging.getLogger(__name__)


def _resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _cache_key(stage, config_data, corpus_sha256, queries):
    return stage_cache_key(stage, config_data, corpus_sha256, queries)


def run(config_path: str):
    import numpy as np
    import torch

    from bench_audit.dataset_builder import build_real_datasets
    from bench_audit.evaluator import evaluate_on_test, sweep_thresholds
    from bench_audit.plotting import (
        plot_leak_heatmap,
        plot_lsh_scaling,
        plot_threshold_sweep,
    )
    from bench_audit.report import write_audit_artifacts, write_json, write_markdown
    from bench_audit.resources import PeakRssMonitor, current_rss_gib
    from bench_audit.stage1_ngram import ExactNgramDetector
    from bench_audit.stage2_minhash_lsh import (
        SlidingMinHashLSH,
        benchmark_lsh_vs_bruteforce,
    )
    from bench_audit.stage3_embeddings import DenseEmbeddingDetector
    from bench_audit.stage4_probing import ModelBehavioralProber

    cfg = AuditConfig.from_yaml(config_path)
    config_data = asdict(cfg)
    reports = _resolve_path(cfg.output_dir)
    assets = _resolve_path(cfg.asset_dir)
    checkpoints = _resolve_path(cfg.checkpoint_dir)
    reports.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)

    pipeline_started = time.perf_counter()
    stage_measurements = {}
    with PeakRssMonitor() as process_memory:
        started = time.perf_counter()
        corpus, truth = build_real_datasets(
            cfg,
            str(reports),
            cache_dir=checkpoints / "dataset",
        )
        actual_corpus_size = len(corpus)
        corpus_sha256 = truth.attrs["corpus_sha256"]
        stage_measurements["dataset"] = {
            "elapsed_seconds": time.perf_counter() - started,
            "rss_gib": current_rss_gib(),
        }
        LOGGER.info(
            "Dataset ready: docs=%d eval_items=%d seed=%d corpus_sha256=%s",
            len(corpus), len(truth), cfg.seed, corpus_sha256,
        )

        query_texts = truth["formatted_text"].tolist()
        cache_key = _cache_key(
            "stage1", config_data, corpus_sha256, query_texts
        )
        cache_path = checkpoints / "stage1.npz"
        cached = load_array_checkpoint(cache_path, cache_key)
        if cached is not None:
            stage1_scores = cached["scores"]
            stage1_measurement = json.loads(str(cached["measurement"].item()))
            LOGGER.info("Stage 1 scores restored from checkpoint")
        else:
            started = time.perf_counter()
            stage1 = ExactNgramDetector(cfg.stage1_ngram_n).fit(corpus)
            stage1_scores = stage1.score_batch(query_texts)
            stage1_measurement = {
                "index_build_seconds": stage1.index_build_seconds,
                "indexed_hashes": int(len(stage1.hashes)),
                "peak_rss_gib": stage1.peak_rss_gib,
            }
            save_array_checkpoint(
                cache_path, cache_key,
                scores=stage1_scores,
                measurement=np.asarray(json.dumps(stage1_measurement)),
            )
            del stage1
            gc.collect()
            LOGGER.info("Stage 1 exact n-gram complete (%.1fs)", time.perf_counter()-started)
        stage_measurements["stage1"] = {
            **stage1_measurement,
            "elapsed_seconds": stage1_measurement.get("index_build_seconds", 0.0),
        }

        benchmark_positions = np.linspace(
            0, len(query_texts) - 1,
            min(cfg.lsh_benchmark_query_count, len(query_texts)),
            dtype=int,
        )
        benchmark_queries = [query_texts[i] for i in benchmark_positions]
        cache_key = _cache_key(
            "stage2", config_data, corpus_sha256, query_texts
        )
        cache_path = checkpoints / "stage2.npz"
        cached = load_array_checkpoint(cache_path, cache_key)
        if cached is not None:
            stage2_scores = cached["scores"]
            lsh_benchmark = json.loads(str(cached["benchmark"].item()))
            LOGGER.info("Stage 2 scores and scaling results restored from checkpoint")
        else:
            started = time.perf_counter()
            sizes = cfg.lsh_benchmark_sizes or [cfg.num_corpus_docs]
            reuse_full_index = max(sizes) == len(corpus)
            benchmark_result = benchmark_lsh_vs_bruteforce(
                corpus,
                benchmark_queries,
                sizes=sizes,
                shingle_n=cfg.stage2_shingle_n,
                num_perm=cfg.stage2_num_perm,
                bands=cfg.stage2_bands,
                window_words=cfg.window_words,
                window_stride=cfg.window_stride,
                seed=cfg.seed,
                query_count=cfg.lsh_benchmark_query_count,
                progress_interval=cfg.progress_interval,
                return_largest_index=reuse_full_index,
                retrieval_mode=cfg.lsh_retrieval_mode,
            )
            if reuse_full_index:
                lsh_benchmark, stage2 = benchmark_result
            else:
                lsh_benchmark = benchmark_result
                stage2 = SlidingMinHashLSH(
                    shingle_n=cfg.stage2_shingle_n,
                    num_perm=cfg.stage2_num_perm,
                    bands=cfg.stage2_bands,
                    window_words=cfg.window_words,
                    window_stride=cfg.window_stride,
                    seed=cfg.seed,
                    progress_interval=cfg.progress_interval,
                    retrieval_mode=cfg.lsh_retrieval_mode,
                ).fit(corpus)
            stage2_scores = stage2.score_batch(query_texts)
            stage_measurements["stage2"] = {
                "index_build_seconds": stage2.index_build_seconds,
                "num_windows": stage2.num_windows,
                "peak_rss_gib": stage2.peak_rss_gib,
                "elapsed_seconds": time.perf_counter() - started,
            }
            save_array_checkpoint(
                cache_path, cache_key,
                scores=stage2_scores,
                benchmark=np.asarray(json.dumps(lsh_benchmark)),
                measurement=np.asarray(json.dumps(stage_measurements["stage2"])),
            )
            del stage2
            gc.collect()
            LOGGER.info("Stage 2 complete (%.1fs)", time.perf_counter()-started)
        if "stage2" not in stage_measurements:
            stage_measurements["stage2"] = (
                json.loads(str(cached["measurement"].item()))
                if cached is not None and "measurement" in cached
                else {"elapsed_seconds": 0.0, "checkpoint_hit": True}
            )

        cache_key = _cache_key(
            "stage3", config_data, corpus_sha256, query_texts
        )
        cache_path = checkpoints / "stage3.npz"
        cached = load_array_checkpoint(cache_path, cache_key)
        if cached is not None:
            stage3_scores = cached["scores"]
            stage_measurements["stage3"] = json.loads(
                str(cached["measurement"].item())
            )
            LOGGER.info("Stage 3 scores restored from checkpoint")
        else:
            started = time.perf_counter()
            stage3 = DenseEmbeddingDetector(
                cfg.stage3_embed_model,
                cfg.window_words,
                cfg.window_stride,
                batch_size=32,
            ).fit(corpus)
            stage3_scores = stage3.score_batch(query_texts)
            stage_measurements["stage3"] = {
                "elapsed_seconds": time.perf_counter() - started,
                "indexed_windows": int(stage3.index.ntotal),
                "rss_gib": current_rss_gib(),
            }
            save_array_checkpoint(
                cache_path,
                cache_key,
                scores=stage3_scores,
                measurement=np.asarray(json.dumps(stage_measurements["stage3"])),
            )
            stage3.release()
            del stage3
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            LOGGER.info("Stage 3 embeddings complete (%.1fs)", time.perf_counter()-started)

        del corpus
        gc.collect()

        cache_key = _cache_key(
            "stage4", config_data, corpus_sha256, query_texts
        )
        cache_path = checkpoints / "stage4.npz"
        cached = load_array_checkpoint(cache_path, cache_key)
        if cached is not None:
            stage4_scores = cached["scores"]
            base_correct = cached["base_correct"]
            lora_correct = cached["lora_correct"]
            stage_measurements["stage4"] = json.loads(
                str(cached["measurement"].item())
            )
            LOGGER.info("Stage 4 scores and model predictions restored from checkpoint")
        else:
            started = time.perf_counter()
            prober = ModelBehavioralProber(
                cfg.stage4_llm_model,
                simulate_contamination=cfg.simulate_lora_contamination,
                max_train_items=cfg.leaks_per_type * 4,
            ).load()
            records = truth.to_dict("records")
            contaminated_rows = truth[
                truth["is_contaminated"] == 1
            ].to_dict("records")
            prober.fine_tune_lora(
                contaminated_rows,
                adapter_path=checkpoints / "lora_adapters" / cache_key,
            )
            stage4_scores, _ = prober.score_rows(records, use_adapter=True)
            base_correct = prober.predict_mmlu_correct(records, use_adapter=False)
            lora_correct = prober.predict_mmlu_correct(records, use_adapter=True)
            stage_measurements["stage4"] = {
                "elapsed_seconds": time.perf_counter() - started,
                "rss_gib": current_rss_gib(),
            }
            save_array_checkpoint(
                cache_path,
                cache_key,
                scores=stage4_scores,
                base_correct=base_correct,
                lora_correct=lora_correct,
                measurement=np.asarray(json.dumps(stage_measurements["stage4"])),
            )
            del prober, records, contaminated_rows
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            LOGGER.info("Stage 4 behavioral probing complete (%.1fs)", time.perf_counter()-started)

        stage_scores = {
            "Stage 1: Exact N-gram": stage1_scores,
            "Stage 2: MinHash-LSH": stage2_scores,
            "Stage 3: Dense Embeddings": stage3_scores,
            "Stage 4: Behavioral Probing": stage4_scores,
        }
        thresholds_grid = np.linspace(0.05, 0.95, cfg.threshold_grid_steps)
        sweep, calibrated = sweep_thresholds(
            truth, stage_scores, thresholds_grid, cfg.max_fpr
        )
        sweep.to_csv(reports / "threshold_sweep.csv", index=False)
        test_evaluation, test_truth = evaluate_on_test(
            truth,
            stage_scores,
            calibrated,
            max_fpr=cfg.max_fpr,
            calibration_folds=cfg.calibration_folds,
            stage_calibration_details=sweep.attrs.get(
                "calibration_details", {}
            ),
        )
        write_audit_artifacts(reports, test_truth, stage_scores)

        test_indices = test_truth.index.to_numpy(dtype=int)
        contaminated_mask = test_truth["is_contaminated"].to_numpy(dtype=bool)
        keep_mask = test_truth["meta_pred"].to_numpy(dtype=int) == 0
        test_base = base_correct[test_indices]
        test_lora = lora_correct[test_indices]

        def average(values, mask):
            return float(np.mean(values[mask])) if mask.any() else 0.0

        accuracy_impact = {
            "Clean Base Model": {
                "raw_accuracy": average(test_base, np.ones(len(test_base), dtype=bool)),
                "contaminated_accuracy": average(test_base, contaminated_mask),
                "decontaminated_accuracy": average(test_base, keep_mask),
                "inflation_delta": average(test_base, contaminated_mask) - average(test_base, keep_mask),
            },
            "LoRA-Contaminated Model": {
                "raw_accuracy": average(test_lora, np.ones(len(test_lora), dtype=bool)),
                "contaminated_accuracy": average(test_lora, contaminated_mask),
                "decontaminated_accuracy": average(test_lora, keep_mask),
                "inflation_delta": average(test_lora, contaminated_mask) - average(test_lora, keep_mask),
            },
        }

        test_labels = test_truth["is_contaminated"].to_numpy(dtype=int)
        test_predictions = test_truth["meta_pred"].to_numpy(dtype=int)
        false_positive_mask = (test_labels == 0) & (test_predictions == 1)
        false_negative_mask = (test_labels == 1) & (test_predictions == 0)
        error_analysis = {
            "false_positives": int(false_positive_mask.sum()),
            "false_negatives": int(false_negative_mask.sum()),
            "false_positives_by_subject": test_truth.loc[
                false_positive_mask, "subject"
            ].value_counts().to_dict(),
            "false_negatives_by_subject": test_truth.loc[
                false_negative_mask, "subject"
            ].value_counts().to_dict(),
            "false_negatives_by_leak_type": test_truth.loc[
                false_negative_mask, "leak_type"
            ].value_counts().to_dict(),
            "test_contamination_counts": test_truth["leak_type"].value_counts().to_dict(),
            "stage_score_means": {},
        }
        test_indices = test_truth.index.to_numpy(dtype=int)
        for stage_name, scores in stage_scores.items():
            values = np.asarray(scores[test_indices], dtype=float)
            error_analysis["stage_score_means"][stage_name] = {
                "clean": float(np.mean(values[test_labels == 0]))
                if np.any(test_labels == 0) else 0.0,
                "contaminated": float(np.mean(values[test_labels == 1]))
                if np.any(test_labels == 1) else 0.0,
            }

        report_payload = {
            "configuration": config_data,
            "corpus_size": actual_corpus_size,
            "evaluation_items": int(len(truth)),
            "seed": cfg.seed,
            "corpus_sha256": corpus_sha256,
            "hardware": {
                "cuda_available": bool(torch.cuda.is_available()),
                "torch_dtype": "bfloat16" if torch.cuda.is_available() else "float32",
            },
            "thresholds": calibrated,
            "test_evaluation": test_evaluation,
            "lsh_benchmark": lsh_benchmark,
            "accuracy_impact": accuracy_impact,
            "error_analysis": error_analysis,
            "threshold_sweep": sweep.to_dict(orient="records"),
            "calibration": {
                "split_counts": truth["split"].value_counts().to_dict(),
                "test_fpr_constraint": cfg.max_fpr,
                "calibration_method": "stratified out-of-fold validation; test set isolated",
                **test_truth.attrs.get("meta_calibration", {}),
                "detectors": test_truth.attrs.get("calibration_details", {}),
                "data_funnel_or_baseline": (
                    "logical OR of individually calibrated Stage 1/2 decisions; "
                    "no independent FPR guarantee"
                ),
            },
            "resource_measurements": {
                "stages": stage_measurements,
                "peak_process_rss_gib": process_memory.peak_gib,
                "final_rss_gib": current_rss_gib(),
                "total_elapsed_seconds": time.perf_counter() - pipeline_started,
                "target_peak_ram_gib": 15.0,
            },
        }
        write_json(reports / "audit_report.json", report_payload)
        write_markdown(reports / "audit_report.md", report_payload)
        plot_threshold_sweep(sweep, calibrated, str(assets))
        plot_lsh_scaling(lsh_benchmark, str(assets))
        plot_leak_heatmap(test_evaluation, str(assets))
        LOGGER.info(
            "Audit complete. output=%s assets=%s elapsed=%.1fs peak_RSS=%.2fGiB",
            reports, assets, time.perf_counter()-pipeline_started,
            process_memory.peak_gib,
        )


def main():
    parser = argparse.ArgumentParser(description="Run bench-audit contamination pipeline")
    parser.add_argument("--config", default="configs/audit.yaml")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run(args.config)


if __name__ == "__main__":
    main()
