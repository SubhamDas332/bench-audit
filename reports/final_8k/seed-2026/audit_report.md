# Benchmark Contamination Audit Report

## Run Configuration

- Corpus documents: 8000
- Evaluation items: 800
- Random seed: 2026
- Corpus SHA-256: `3e6902fbb5f33cbfa3b2e0714b9e4f95e56faa5f75fbae312b95f192945d6790`

```yaml
seed: 2026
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
output_dir: reports/final_8k/seed-2026
asset_dir: assets/final_8k/seed-2026
checkpoint_dir: reports/final_8k/seed-2026/checkpoints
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
- Out-of-fold threshold: N/A
- Out-of-fold FPR: 0.025
- Method: stratified out-of-fold validation predictions (5 folds; requested 5)

| Meta-classifier feature | Logistic coefficient |
|---|---:|
| Stage 1: Exact N-gram | 0.877024 |
| Stage 2: MinHash-LSH | 1.580685 |
| Stage 3: Dense Embeddings | 0.645124 |
| Stage 4: Behavioral Probing | 0.067045 |

## Calibration Thresholds

| Stage | Optimal threshold |
|---|---:|
| Stage 1: Exact N-gram | 0.5208 |
| Stage 2: MinHash-LSH | 0.4545 |
| Stage 3: Dense Embeddings | 0.9432 |
| Stage 4: Behavioral Probing | 0.2507 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.9794 |

## Calibration Constraint Details

| Detector | Threshold | Clean validation | Contaminated validation | Allowed FP | Observed FP | Validation FPR | Validation F1 | Constraint satisfied | Method | Candidates |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| Stage 1: Exact N-gram | 0.520833333333 | 160 | 40 | 4 | 3 | 0.018750 | 0.788732 | True | fixed detector; validation score calibration | 25 |
| Stage 2: MinHash-LSH | 0.454545454545 | 160 | 40 | 4 | 4 | 0.025000 | 0.646154 | True | fixed detector; validation score calibration | 153 |
| Stage 3: Dense Embeddings | 0.943211078644 | 160 | 40 | 4 | 4 | 0.025000 | 0.428571 | True | fixed detector; validation score calibration | 201 |
| Stage 4: Behavioral Probing | 0.250659515756 | 160 | 40 | 4 | 4 | 0.025000 | 0.086957 | True | fixed detector; validation score calibration | 201 |
| Data Funnel (Strictly Calibrated) | 1.02142857143 | 160 | 40 | 4 | 3 | 0.018750 | 0.821918 | True | validation calibration of max(stage1/threshold1, stage2/threshold2) | 142 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.979426599162 | 160 | 40 | 4 | 4 | 0.025000 | 0.646154 | True | stratified out-of-fold validation predictions (5 folds; requested 5) | 201 |

## Held-Out Test Metrics

| Pipeline | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 0.8557 | 0.6917 | 0.7650 | 0.0292 | 0.9488 | 0.8931 |
| Stage 2: MinHash-LSH | 0.7917 | 0.4750 | 0.5938 | 0.0312 | 0.9734 | 0.8876 |
| Stage 3: Dense Embeddings | 0.7600 | 0.3167 | 0.4471 | 0.0250 | 0.8920 | 0.7557 |
| Stage 4: Behavioral Probing | 0.7143 | 0.0417 | 0.0787 | 0.0042 | 0.6435 | 0.3296 |
| Data Funnel (Stage 1 + Stage 2) | 0.8416 | 0.7083 | 0.7692 | 0.0333 | 0.9828 | 0.9401 |
| Data Funnel (Strictly Calibrated) | 0.8660 | 0.7000 | 0.7742 | 0.0271 | 0.9828 | 0.9401 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.8026 | 0.5083 | 0.6224 | 0.0312 | 0.9684 | 0.8897 |

## Leak-Type Recall Matrix

| Pipeline | exact | buried | noisy | paraphrased | clean FPR |
|---|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 1.0000 | 1.0000 | 0.1000 | 0.6667 | 0.0292 |
| Stage 2: MinHash-LSH | 0.9667 | 0.5000 | 0.1000 | 0.3333 | 0.0312 |
| Stage 3: Dense Embeddings | 0.9667 | 0.1333 | 0.0667 | 0.1000 | 0.0250 |
| Stage 4: Behavioral Probing | 0.0667 | 0.0000 | 0.0333 | 0.0667 | 0.0042 |
| Data Funnel (Stage 1 + Stage 2) | 1.0000 | 1.0000 | 0.1000 | 0.7333 | 0.0333 |
| Data Funnel (Strictly Calibrated) | 1.0000 | 1.0000 | 0.0667 | 0.7333 | 0.0271 |
| Calibrated Meta-Classifier (Stages 1–4) | 1.0000 | 0.7000 | 0.1000 | 0.2333 | 0.0312 |

## Error Analysis

- False positives: 15
- False negatives: 59

### False Positives by Subject

| Subject | Count |
|---|---:|
| moral_scenarios | 15 |

### False Negatives by Subject

| Subject | Count |
|---|---:|
| miscellaneous | 5 |
| high_school_macroeconomics | 3 |
| high_school_european_history | 3 |
| philosophy | 3 |
| high_school_microeconomics | 3 |
| high_school_psychology | 3 |
| prehistory | 3 |
| security_studies | 2 |
| computer_security | 2 |
| professional_law | 2 |
| international_law | 2 |
| high_school_statistics | 2 |
| high_school_government_and_politics | 2 |
| human_aging | 2 |
| marketing | 2 |
| high_school_us_history | 2 |
| machine_learning | 1 |
| public_relations | 1 |
| conceptual_physics | 1 |
| moral_scenarios | 1 |
| logical_fallacies | 1 |
| virology | 1 |
| business_ethics | 1 |
| high_school_mathematics | 1 |
| human_sexuality | 1 |
| professional_accounting | 1 |
| us_foreign_policy | 1 |
| college_mathematics | 1 |
| high_school_world_history | 1 |
| professional_medicine | 1 |
| elementary_mathematics | 1 |
| high_school_biology | 1 |
| moral_disputes | 1 |
| professional_psychology | 1 |

## LSH Scaling Benchmark

| Corpus docs | Windows | LSH build (s) | Brute build (s) | LSH mean/median/p95 ms | Brute mean/median/p95 ms | LSH QPS | Candidate reduction | Mean unique candidates | Empty candidate rate | Full retrieval recall | LSH-bucket recall | Peak RSS (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 7183 | 1.85 | 0.21 | 10.2224/7.0766/33.0261 | 8.9224/6.3359/19.7387 | 97.82 | 0.994250 | 41.3 | 0.090000 | 1.000000 | 0.170000 | 1.22 |
| 2000 | 14370 | 3.64 | 0.42 | 23.3570/16.5160/75.2925 | 17.7010/12.5680/37.4231 | 42.81 | 0.994086 | 85.0 | 0.050000 | 1.000000 | 0.160000 | 1.27 |
| 4000 | 28544 | 7.09 | 0.84 | 47.2843/32.3902/153.4362 | 36.8592/25.1209/82.1069 | 21.15 | 0.994051 | 169.8 | 0.020000 | 1.000000 | 0.180000 | 1.37 |
| 8000 | 57576 | 14.26 | 1.70 | 144.5852/99.2004/468.2618 | 74.5489/53.4048/164.9267 | 6.92 | 0.994118 | 338.7 | 0.020000 | 1.000000 | 0.265000 | 1.56 |

## Benchmark Accuracy Impact

| Model | Raw MMLU | Contaminated subset | Decontaminated clean | Inflation delta |
|---|---:|---:|---:|---:|
| Clean Base Model | 0.5600 | 0.5083 | 0.5802 | -0.0718 |
| LoRA-Contaminated Model | 0.5617 | 0.7333 | 0.5553 | 0.1780 |

## Resource Measurements

- Peak process RSS: 4.48 GiB
- Final RSS: 3.01 GiB
- Total elapsed: 926.9 seconds

| Stage | Elapsed (s) |
|---|---:|
| dataset | 13.90 |
| stage1 | 1.34 |
| stage2 | 186.65 |
| stage3 | 35.99 |
| stage4 | 683.87 |
