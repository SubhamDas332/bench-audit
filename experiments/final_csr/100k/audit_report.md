# Benchmark Contamination Audit Report

## Run Configuration

- Corpus documents: 100000
- Evaluation items: 800
- Random seed: 42
- Corpus SHA-256: `12107a34aaa896aacbfcded30680a8483d628978e411d180d892efad00e4fab9`

```yaml
seed: 42
corpus_dataset: HuggingFaceFW/fineweb
corpus_config: sample-10BT
num_corpus_docs: 100000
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
output_dir: reports/final_100k
asset_dir: assets/final_100k
checkpoint_dir: reports/final_100k/checkpoints
lsh_benchmark_sizes: [1000, 5000, 10000, 25000, 50000, 100000]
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
- Out-of-fold threshold: 0.22
- Out-of-fold FPR: 0.0375
- Method: stratified out-of-fold validation; test set isolated

| Meta-classifier feature | Logistic coefficient |
|---|---:|
| Stage 1: Exact N-gram | 1.407837 |
| Stage 2: MinHash-LSH | 0.961040 |
| Stage 3: Dense Embeddings | 0.787914 |
| Stage 4: Behavioral Probing | 0.203534 |

## Calibration Thresholds

| Stage | Optimal threshold |
|---|---:|
| Stage 1: Exact N-gram | 0.5500 |
| Stage 2: MinHash-LSH | 0.3500 |
| Stage 3: Dense Embeddings | 0.9250 |
| Stage 4: Behavioral Probing | 0.2000 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.2200 |

## Held-Out Test Metrics

| Pipeline | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 0.8750 | 0.6417 | 0.7404 | 0.0229 | 0.9459 | 0.8781 |
| Stage 2: MinHash-LSH | 0.6848 | 0.5250 | 0.5943 | 0.0604 | 0.9596 | 0.8358 |
| Stage 3: Dense Embeddings | 0.5735 | 0.3250 | 0.4149 | 0.0604 | 0.8310 | 0.6451 |
| Stage 4: Behavioral Probing | 0.3784 | 0.1167 | 0.1783 | 0.0479 | 0.5952 | 0.2924 |
| Data Funnel (Stage 1 + Stage 2) | 0.7387 | 0.6833 | 0.7100 | 0.0604 | 0.9716 | 0.8997 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.7417 | 0.9333 | 0.8266 | 0.0813 | 0.9504 | 0.8457 |

## Leak-Type Recall Matrix

| Pipeline | exact | buried | noisy | paraphrased | clean FPR |
|---|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 1.0000 | 1.0000 | 0.0000 | 0.5667 | 0.0229 |
| Stage 2: MinHash-LSH | 0.8667 | 0.7333 | 0.0667 | 0.4333 | 0.0604 |
| Stage 3: Dense Embeddings | 0.8333 | 0.3000 | 0.0333 | 0.1333 | 0.0604 |
| Stage 4: Behavioral Probing | 0.1667 | 0.1000 | 0.0667 | 0.1333 | 0.0479 |
| Data Funnel (Stage 1 + Stage 2) | 1.0000 | 1.0000 | 0.0667 | 0.6667 | 0.0604 |
| Calibrated Meta-Classifier (Stages 1–4) | 1.0000 | 1.0000 | 0.7667 | 0.9667 | 0.0813 |

## Error Analysis

- False positives: 39
- False negatives: 8

### False Positives by Subject

| Subject | Count |
|---|---:|
| moral_scenarios | 29 |
| elementary_mathematics | 1 |
| moral_disputes | 1 |
| human_sexuality | 1 |
| high_school_macroeconomics | 1 |
| econometrics | 1 |
| logical_fallacies | 1 |
| professional_law | 1 |
| nutrition | 1 |
| college_biology | 1 |
| astronomy | 1 |

### False Negatives by Subject

| Subject | Count |
|---|---:|
| miscellaneous | 2 |
| high_school_geography | 1 |
| clinical_knowledge | 1 |
| world_religions | 1 |
| computer_security | 1 |
| high_school_psychology | 1 |
| philosophy | 1 |

## LSH Scaling Benchmark

| Corpus docs | Windows | LSH build (s) | Brute build (s) | LSH mean/median/p95 ms | Brute mean/median/p95 ms | LSH QPS | Candidate reduction | Mean unique candidates | Empty candidate rate | Full retrieval recall | LSH-bucket recall | Peak RSS (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 7195 | 1.87 | 0.22 | 10.3381/6.3985/34.0133 | 10.0092/5.3230/21.6017 | 96.73 | 0.994991 | 36.0 | 0.090000 | 1.000000 | 0.160000 | 1.69 |
| 5000 | 35831 | 8.95 | 1.07 | 58.5345/35.9703/194.3043 | 46.9809/27.6398/97.7592 | 17.08 | 0.994877 | 183.6 | 0.050000 | 1.000000 | 0.130000 | 1.73 |
| 10000 | 72393 | 18.12 | 2.17 | 154.9719/94.3469/516.2302 | 98.7906/58.1948/208.1518 | 6.45 | 0.994913 | 368.2 | 0.050000 | 1.000000 | 0.140000 | 1.88 |
| 25000 | 182276 | 45.75 | 5.44 | 805.5347/487.5833/2722.9277 | 244.9766/144.0913/515.1567 | 1.24 | 0.994842 | 940.2 | 0.030000 | 1.000000 | 0.180000 | 2.37 |
| 50000 | 364770 | 92.25 | 11.03 | 1549.3686/939.1823/5214.3079 | 484.3697/289.2441/1009.6547 | 0.65 | 0.994831 | 1885.4 | 0.030000 | 1.000000 | 0.226667 | 3.67 |
| 100000 | 729613 | 184.98 | 21.89 | 2897.0121/1750.7700/9701.6806 | 965.8986/577.7674/2015.5125 | 0.35 | 0.994828 | 3773.8 | 0.010000 | 1.000000 | 0.330000 | 5.68 |

## Benchmark Accuracy Impact

| Model | Raw MMLU | Contaminated subset | Decontaminated clean | Inflation delta |
|---|---:|---:|---:|---:|
| Clean Base Model | 0.5400 | 0.5583 | 0.5679 | -0.0096 |
| LoRA-Contaminated Model | 0.5900 | 0.7250 | 0.5835 | 0.1415 |

## Resource Measurements

- Peak process RSS: 6.13 GiB
- Final RSS: 5.02 GiB
- Total elapsed: 4697.0 seconds

| Stage | Elapsed (s) |
|---|---:|
| dataset | 21.58 |
| stage1 | 16.89 |
| stage2 | 3537.97 |
| stage3 | 436.18 |
| stage4 | 682.64 |
