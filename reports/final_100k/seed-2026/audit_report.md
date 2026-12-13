# Benchmark Contamination Audit Report

## Run Configuration

- Corpus documents: 100000
- Evaluation items: 800
- Random seed: 2026
- Corpus SHA-256: `106614f257ef39b2af6a519f63c56a11eb0941df8541a2250652b3aba9182b7f`

```yaml
seed: 2026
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
output_dir: reports/final_100k/seed-2026
asset_dir: assets/final_100k/seed-2026
checkpoint_dir: reports/final_100k/seed-2026/checkpoints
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
- Out-of-fold threshold: N/A
- Out-of-fold FPR: 0.025
- Method: stratified out-of-fold validation predictions (5 folds; requested 5)

| Meta-classifier feature | Logistic coefficient |
|---|---:|
| Stage 1: Exact N-gram | 0.932055 |
| Stage 2: MinHash-LSH | 1.344790 |
| Stage 3: Dense Embeddings | 0.884222 |
| Stage 4: Behavioral Probing | 0.084695 |

## Calibration Thresholds

| Stage | Optimal threshold |
|---|---:|
| Stage 1: Exact N-gram | 0.5248 |
| Stage 2: MinHash-LSH | 0.4559 |
| Stage 3: Dense Embeddings | 0.9432 |
| Stage 4: Behavioral Probing | 0.2766 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.9878 |

## Calibration Constraint Details

| Detector | Threshold | Clean validation | Contaminated validation | Allowed FP | Observed FP | Validation FPR | Validation F1 | Constraint satisfied | Method | Candidates |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| Stage 1: Exact N-gram | 0.524822695035 | 160 | 40 | 4 | 3 | 0.018750 | 0.753623 | True | fixed detector; validation score calibration | 25 |
| Stage 2: MinHash-LSH | 0.455882352941 | 160 | 40 | 4 | 4 | 0.025000 | 0.625000 | True | fixed detector; validation score calibration | 149 |
| Stage 3: Dense Embeddings | 0.943210959435 | 160 | 40 | 4 | 4 | 0.025000 | 0.400000 | True | fixed detector; validation score calibration | 201 |
| Stage 4: Behavioral Probing | 0.276605437801 | 160 | 40 | 4 | 2 | 0.012500 | 0.046512 | True | fixed detector; validation score calibration | 201 |
| Data Funnel (Strictly Calibrated) | 1 | 160 | 40 | 4 | 4 | 0.025000 | 0.777778 | True | validation calibration of max(stage1/threshold1, stage2/threshold2) | 138 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.987845064542 | 160 | 40 | 4 | 4 | 0.025000 | 0.456140 | True | stratified out-of-fold validation predictions (5 folds; requested 5) | 201 |

## Held-Out Test Metrics

| Pipeline | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 0.8557 | 0.6917 | 0.7650 | 0.0292 | 0.9523 | 0.8991 |
| Stage 2: MinHash-LSH | 0.8030 | 0.4417 | 0.5699 | 0.0271 | 0.9732 | 0.8825 |
| Stage 3: Dense Embeddings | 0.7692 | 0.3333 | 0.4651 | 0.0250 | 0.8860 | 0.7484 |
| Stage 4: Behavioral Probing | 1.0000 | 0.0167 | 0.0328 | 0.0000 | 0.6412 | 0.3273 |
| Data Funnel (Stage 1 + Stage 2) | 0.8557 | 0.6917 | 0.7650 | 0.0292 | 0.9837 | 0.9406 |
| Data Funnel (Strictly Calibrated) | 0.8557 | 0.6917 | 0.7650 | 0.0292 | 0.9837 | 0.9406 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.8358 | 0.4667 | 0.5989 | 0.0229 | 0.9614 | 0.8738 |

## Leak-Type Recall Matrix

| Pipeline | exact | buried | noisy | paraphrased | clean FPR |
|---|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 1.0000 | 1.0000 | 0.1000 | 0.6667 | 0.0292 |
| Stage 2: MinHash-LSH | 0.9667 | 0.5000 | 0.1000 | 0.2000 | 0.0271 |
| Stage 3: Dense Embeddings | 0.9667 | 0.1333 | 0.1333 | 0.1000 | 0.0250 |
| Stage 4: Behavioral Probing | 0.0000 | 0.0000 | 0.0333 | 0.0333 | 0.0000 |
| Data Funnel (Stage 1 + Stage 2) | 1.0000 | 1.0000 | 0.1000 | 0.6667 | 0.0292 |
| Data Funnel (Strictly Calibrated) | 1.0000 | 1.0000 | 0.1000 | 0.6667 | 0.0292 |
| Calibrated Meta-Classifier (Stages 1–4) | 1.0000 | 0.5667 | 0.0667 | 0.2333 | 0.0229 |

## Error Analysis

- False positives: 11
- False negatives: 64

### False Positives by Subject

| Subject | Count |
|---|---:|
| moral_scenarios | 11 |

### False Negatives by Subject

| Subject | Count |
|---|---:|
| miscellaneous | 5 |
| philosophy | 4 |
| prehistory | 4 |
| high_school_macroeconomics | 3 |
| high_school_european_history | 3 |
| high_school_microeconomics | 3 |
| professional_law | 3 |
| high_school_psychology | 3 |
| marketing | 3 |
| security_studies | 2 |
| international_law | 2 |
| high_school_statistics | 2 |
| moral_scenarios | 2 |
| virology | 2 |
| professional_psychology | 2 |
| high_school_government_and_politics | 2 |
| human_aging | 2 |
| high_school_world_history | 2 |
| high_school_us_history | 2 |
| machine_learning | 1 |
| public_relations | 1 |
| conceptual_physics | 1 |
| logical_fallacies | 1 |
| computer_security | 1 |
| business_ethics | 1 |
| high_school_mathematics | 1 |
| human_sexuality | 1 |
| professional_accounting | 1 |
| college_mathematics | 1 |
| professional_medicine | 1 |
| elementary_mathematics | 1 |
| high_school_biology | 1 |

## LSH Scaling Benchmark

| Corpus docs | Windows | LSH build (s) | Brute build (s) | LSH mean/median/p95 ms | Brute mean/median/p95 ms | LSH QPS | Candidate reduction | Mean unique candidates | Empty candidate rate | Full retrieval recall | LSH-bucket recall | Peak RSS (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 7181 | 1.89 | 0.22 | 10.8115/7.4834/34.4968 | 10.4215/6.5455/25.5295 | 92.49 | 0.994438 | 39.9 | 0.090000 | 1.000000 | 0.100000 | 1.73 |
| 5000 | 35833 | 8.91 | 1.08 | 61.3031/42.7209/195.4558 | 47.0326/33.2593/105.9581 | 16.31 | 0.994303 | 204.1 | 0.030000 | 1.000000 | 0.050000 | 1.90 |
| 10000 | 72391 | 18.10 | 2.17 | 167.7891/117.4951/542.3369 | 90.3267/65.9200/194.8739 | 5.96 | 0.994381 | 406.8 | 0.030000 | 1.000000 | 0.070000 | 2.05 |
| 25000 | 182240 | 45.88 | 5.53 | 432.5109/298.5971/1393.6489 | 229.8301/165.4598/502.5302 | 2.31 | 0.994318 | 1035.6 | 0.010000 | 1.000000 | 0.200000 | 2.78 |
| 50000 | 364760 | 92.40 | 11.05 | 1598.0852/1097.6246/5167.1788 | 464.1024/336.4964/1007.3854 | 0.63 | 0.994300 | 2079.2 | 0.000000 | 1.000000 | 0.210000 | 3.66 |
| 100000 | 729560 | 184.92 | 22.13 | 2996.0770/2057.5745/9731.6759 | 926.3883/663.2424/2036.8622 | 0.33 | 0.994313 | 4149.0 | 0.000000 | 1.000000 | 0.332500 | 5.83 |

## Benchmark Accuracy Impact

| Model | Raw MMLU | Contaminated subset | Decontaminated clean | Inflation delta |
|---|---:|---:|---:|---:|
| Clean Base Model | 0.5600 | 0.5083 | 0.5760 | -0.0677 |
| LoRA-Contaminated Model | 0.5567 | 0.7083 | 0.5516 | 0.1567 |

## Resource Measurements

- Peak process RSS: 7.41 GiB
- Final RSS: 5.20 GiB
- Total elapsed: 4735.7 seconds

| Stage | Elapsed (s) |
|---|---:|
| dataset | 23.76 |
| stage1 | 17.21 |
| stage2 | 3567.58 |
| stage3 | 435.51 |
| stage4 | 686.19 |
