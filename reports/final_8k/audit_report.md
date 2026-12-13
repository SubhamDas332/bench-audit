# Benchmark Contamination Audit Report

## Run Configuration

- Corpus documents: 8000
- Evaluation items: 800
- Random seed: 42
- Corpus SHA-256: `cee372fa7f3e6c9829575f5b49c95647fda4418ac16eb3513283ef271ccc30b2`

```yaml
seed: 42
corpus_dataset: HuggingFaceFW/fineweb
corpus_config: sample-10BT
num_corpus_docs: 8000
eval_dataset: cais/mmlu
num_eval_items: 800
leaks_per_type: 40
val_ratio: 0.25
window_words: 80
window_stride: 40
stage1_ngram_n: 8
stage2_shingle_n: 3
stage2_num_perm: 128
stage2_bands: 64
stage3_embed_model: BAAI/bge-small-en-v1.5
stage4_llm_model: Qwen/Qwen2.5-1.5B
simulate_lora_contamination: True
max_fpr: 0.025
threshold_grid_steps: 37
output_dir: reports/final_8k
asset_dir: assets/final_8k
checkpoint_dir: reports/final_8k/checkpoints
lsh_benchmark_sizes: [1000, 2000, 4000, 8000]
lsh_benchmark_query_count: 100
lsh_retrieval_mode: hybrid
calibration_folds: 5
progress_interval: 1000
```

## Calibration and Split Isolation

- Split counts: {'test': 600, 'val': 200}
- Calibration examples: 200
- Calibration folds: 5
- Validation FPR constraint: 0.0250
- Out-of-fold threshold: 0.95
- Out-of-fold FPR: 0.025
- Method: stratified out-of-fold validation; test set isolated

| Meta-classifier feature | Logistic coefficient |
|---|---:|
| Stage 1: Exact N-gram | 0.818107 |
| Stage 2: MinHash-LSH | 1.979770 |
| Stage 3: Dense Embeddings | 0.462719 |
| Stage 4: Behavioral Probing | 0.342314 |

## Calibration Thresholds

| Stage | Optimal threshold |
|---|---:|
| Stage 1: Exact N-gram | 0.5500 |
| Stage 2: MinHash-LSH | 0.3500 |
| Stage 3: Dense Embeddings | 0.9000 |
| Stage 4: Behavioral Probing | 0.2000 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.9500 |

## Held-Out Test Metrics

| Pipeline | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 0.8791 | 0.6667 | 0.7583 | 0.0229 | 0.9512 | 0.8886 |
| Stage 2: MinHash-LSH | 0.6882 | 0.5333 | 0.6009 | 0.0604 | 0.9621 | 0.8387 |
| Stage 3: Dense Embeddings | 0.6420 | 0.4333 | 0.5174 | 0.0604 | 0.8839 | 0.6935 |
| Stage 4: Behavioral Probing | 0.4054 | 0.1250 | 0.1911 | 0.0458 | 0.5844 | 0.2829 |
| Data Funnel (Stage 1 + Stage 2) | 0.7411 | 0.6917 | 0.7155 | 0.0604 | 0.9744 | 0.9044 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.7172 | 0.5917 | 0.6484 | 0.0583 | 0.9601 | 0.8361 |

## Leak-Type Recall Matrix

| Pipeline | exact | buried | noisy | paraphrased | clean FPR |
|---|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 1.0000 | 1.0000 | 0.0000 | 0.6667 | 0.0229 |
| Stage 2: MinHash-LSH | 0.8667 | 0.7333 | 0.0333 | 0.5000 | 0.0604 |
| Stage 3: Dense Embeddings | 0.9000 | 0.3667 | 0.1333 | 0.3333 | 0.0604 |
| Stage 4: Behavioral Probing | 0.2000 | 0.1000 | 0.0667 | 0.1333 | 0.0458 |
| Data Funnel (Stage 1 + Stage 2) | 1.0000 | 1.0000 | 0.0333 | 0.7333 | 0.0604 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.9000 | 0.9000 | 0.0333 | 0.5333 | 0.0583 |

## Error Analysis

- False positives: 28
- False negatives: 49

### False Positives by Subject

| Subject | Count |
|---|---:|
| moral_scenarios | 28 |

### False Negatives by Subject

| Subject | Count |
|---|---:|
| philosophy | 5 |
| high_school_psychology | 5 |
| miscellaneous | 4 |
| professional_law | 3 |
| high_school_world_history | 3 |
| world_religions | 3 |
| professional_psychology | 3 |
| high_school_us_history | 3 |
| computer_security | 3 |
| high_school_geography | 2 |
| elementary_mathematics | 2 |
| moral_disputes | 2 |
| high_school_computer_science | 2 |
| public_relations | 1 |
| high_school_macroeconomics | 1 |
| clinical_knowledge | 1 |
| conceptual_physics | 1 |
| virology | 1 |
| high_school_microeconomics | 1 |
| high_school_statistics | 1 |
| high_school_biology | 1 |
| sociology | 1 |

## LSH Scaling Benchmark

| Corpus docs | Windows | LSH build (s) | Brute build (s) | LSH mean/median/p95 ms | Brute mean/median/p95 ms | LSH QPS | Candidate reduction | Mean unique candidates | Empty candidate rate | Full retrieval recall | LSH-bucket recall | Peak RSS (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 7188 | 3.44 | 0.41 | 17.7830/11.0524/58.4645 | 18.7619/10.3876/42.7384 | 56.23 | 0.994523 | 39.4 | 0.100000 | 1.000000 | 0.180000 | 1.18 |
| 2000 | 14381 | 6.96 | 0.76 | 44.5357/27.4603/146.1718 | 40.4455/21.0482/92.2600 | 22.45 | 0.994336 | 81.5 | 0.050000 | 1.000000 | 0.180000 | 1.23 |
| 4000 | 28561 | 13.72 | 1.54 | 117.0899/76.9483/321.7770 | 76.7512/40.1626/171.2782 | 8.54 | 0.994481 | 157.6 | 0.050000 | 1.000000 | 0.255000 | 1.32 |
| 8000 | 57622 | 27.56 | 3.12 | 339.5708/205.2907/1108.0460 | 156.5122/84.6887/350.2739 | 2.94 | 0.994537 | 314.8 | 0.040000 | 1.000000 | 0.360000 | 1.50 |

## Benchmark Accuracy Impact

| Model | Raw MMLU | Contaminated subset | Decontaminated clean | Inflation delta |
|---|---:|---:|---:|---:|
| Clean Base Model | 0.5400 | 0.5583 | 0.5729 | -0.0145 |
| LoRA-Contaminated Model | 0.5800 | 0.7000 | 0.5888 | 0.1112 |

## Resource Measurements

- Peak process RSS: 4.04 GiB
- Final RSS: 2.49 GiB
- Total elapsed: 716.9 seconds

| Stage | Elapsed (s) |
|---|---:|
| dataset | 0.34 |
| stage1 | 2.47 |
| stage2 | 423.27 |
| stage3 | 95.99 |
| stage4 | 715.40 |
