# Benchmark Contamination Audit Report

## Run Configuration

- Corpus documents: 8000
- Evaluation items: 800
- Random seed: 123
- Corpus SHA-256: `75f0c3a08fedf6d3fec4131e1db452cf7ab463f3551c905ea8ab961f6d7ce463`

```yaml
seed: 123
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
output_dir: reports/final_8k/seed-123
asset_dir: assets/final_8k/seed-123
checkpoint_dir: reports/final_8k/seed-123/checkpoints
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
| Stage 1: Exact N-gram | 1.122382 |
| Stage 2: MinHash-LSH | 0.567454 |
| Stage 3: Dense Embeddings | 0.936135 |
| Stage 4: Behavioral Probing | 0.319934 |

## Calibration Thresholds

| Stage | Optimal threshold |
|---|---:|
| Stage 1: Exact N-gram | 0.7838 |
| Stage 2: MinHash-LSH | 0.5000 |
| Stage 3: Dense Embeddings | 0.9468 |
| Stage 4: Behavioral Probing | 0.3060 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.9561 |

## Calibration Constraint Details

| Detector | Threshold | Clean validation | Contaminated validation | Allowed FP | Observed FP | Validation FPR | Validation F1 | Constraint satisfied | Method | Candidates |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| Stage 1: Exact N-gram | 0.783783783784 | 160 | 40 | 4 | 0 | 0.000000 | 0.769231 | True | fixed detector; validation score calibration | 27 |
| Stage 2: MinHash-LSH | 0.5 | 160 | 40 | 4 | 2 | 0.012500 | 0.622951 | True | fixed detector; validation score calibration | 155 |
| Stage 3: Dense Embeddings | 0.946752667427 | 160 | 40 | 4 | 1 | 0.006250 | 0.586207 | True | fixed detector; validation score calibration | 201 |
| Stage 4: Behavioral Probing | 0.305957619259 | 160 | 40 | 4 | 1 | 0.006250 | 0.136364 | True | fixed detector; validation score calibration | 201 |
| Data Funnel (Strictly Calibrated) | 1 | 160 | 40 | 4 | 2 | 0.012500 | 0.782609 | True | validation calibration of max(stage1/threshold1, stage2/threshold2) | 149 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.956142998713 | 160 | 40 | 4 | 4 | 0.025000 | 0.686567 | True | stratified out-of-fold validation predictions (5 folds; requested 5) | 201 |

## Held-Out Test Metrics

| Pipeline | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 1.0000 | 0.5667 | 0.7234 | 0.0000 | 0.9581 | 0.8921 |
| Stage 2: MinHash-LSH | 0.8169 | 0.4833 | 0.6073 | 0.0271 | 0.9665 | 0.8604 |
| Stage 3: Dense Embeddings | 0.8649 | 0.2667 | 0.4076 | 0.0104 | 0.9045 | 0.7362 |
| Stage 4: Behavioral Probing | 0.5000 | 0.0083 | 0.0164 | 0.0021 | 0.6041 | 0.3063 |
| Data Funnel (Stage 1 + Stage 2) | 0.8506 | 0.6167 | 0.7150 | 0.0271 | 0.9749 | 0.9041 |
| Data Funnel (Strictly Calibrated) | 0.8506 | 0.6167 | 0.7150 | 0.0271 | 0.9749 | 0.9041 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.7294 | 0.5167 | 0.6049 | 0.0479 | 0.9617 | 0.8578 |

## Leak-Type Recall Matrix

| Pipeline | exact | buried | noisy | paraphrased | clean FPR |
|---|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 1.0000 | 1.0000 | 0.0000 | 0.2667 | 0.0000 |
| Stage 2: MinHash-LSH | 0.9667 | 0.6667 | 0.0667 | 0.2333 | 0.0271 |
| Stage 3: Dense Embeddings | 0.9333 | 0.1000 | 0.0000 | 0.0333 | 0.0104 |
| Stage 4: Behavioral Probing | 0.0333 | 0.0000 | 0.0000 | 0.0000 | 0.0021 |
| Data Funnel (Stage 1 + Stage 2) | 1.0000 | 1.0000 | 0.0667 | 0.4000 | 0.0271 |
| Data Funnel (Strictly Calibrated) | 1.0000 | 1.0000 | 0.0667 | 0.4000 | 0.0271 |
| Calibrated Meta-Classifier (Stages 1–4) | 1.0000 | 0.8000 | 0.0667 | 0.2000 | 0.0479 |

## Error Analysis

- False positives: 23
- False negatives: 58

### False Positives by Subject

| Subject | Count |
|---|---:|
| moral_scenarios | 23 |

### False Negatives by Subject

| Subject | Count |
|---|---:|
| high_school_psychology | 5 |
| professional_law | 4 |
| computer_security | 4 |
| electrical_engineering | 3 |
| philosophy | 3 |
| professional_psychology | 3 |
| high_school_geography | 3 |
| prehistory | 2 |
| nutrition | 2 |
| human_sexuality | 2 |
| virology | 2 |
| high_school_chemistry | 2 |
| moral_disputes | 2 |
| security_studies | 2 |
| high_school_mathematics | 2 |
| college_physics | 2 |
| sociology | 1 |
| high_school_european_history | 1 |
| world_religions | 1 |
| abstract_algebra | 1 |
| machine_learning | 1 |
| astronomy | 1 |
| high_school_world_history | 1 |
| professional_medicine | 1 |
| human_aging | 1 |
| public_relations | 1 |
| high_school_physics | 1 |
| miscellaneous | 1 |
| conceptual_physics | 1 |
| high_school_macroeconomics | 1 |
| professional_accounting | 1 |

## LSH Scaling Benchmark

| Corpus docs | Windows | LSH build (s) | Brute build (s) | LSH mean/median/p95 ms | Brute mean/median/p95 ms | LSH QPS | Candidate reduction | Mean unique candidates | Empty candidate rate | Full retrieval recall | LSH-bucket recall | Peak RSS (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 7171 | 1.85 | 0.21 | 9.8996/6.9778/30.6543 | 9.3053/5.8706/20.7987 | 101.01 | 0.994340 | 40.6 | 0.130000 | 1.000000 | 0.230000 | 1.22 |
| 2000 | 14321 | 3.61 | 0.41 | 21.5816/15.1844/66.9323 | 17.7019/11.5305/38.0539 | 46.34 | 0.994288 | 81.8 | 0.100000 | 1.000000 | 0.220000 | 1.27 |
| 4000 | 28458 | 7.06 | 0.85 | 44.1067/30.6947/136.9318 | 34.9126/23.2369/75.7553 | 22.67 | 0.994261 | 163.3 | 0.080000 | 1.000000 | 0.230000 | 1.36 |
| 8000 | 57548 | 14.23 | 1.68 | 132.9522/91.0098/409.6927 | 73.5131/49.3820/163.7372 | 7.52 | 0.994301 | 327.9 | 0.040000 | 1.000000 | 0.350000 | 1.56 |

## Benchmark Accuracy Impact

| Model | Raw MMLU | Contaminated subset | Decontaminated clean | Inflation delta |
|---|---:|---:|---:|---:|
| Clean Base Model | 0.5050 | 0.4833 | 0.5282 | -0.0448 |
| LoRA-Contaminated Model | 0.5400 | 0.7500 | 0.5359 | 0.2141 |

## Resource Measurements

- Peak process RSS: 4.56 GiB
- Final RSS: 3.01 GiB
- Total elapsed: 938.4 seconds

| Stage | Elapsed (s) |
|---|---:|
| dataset | 13.93 |
| stage1 | 1.33 |
| stage2 | 179.78 |
| stage3 | 36.05 |
| stage4 | 702.20 |
