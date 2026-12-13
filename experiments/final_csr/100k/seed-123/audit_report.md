# Benchmark Contamination Audit Report

## Run Configuration

- Corpus documents: 100000
- Evaluation items: 800
- Random seed: 123
- Corpus SHA-256: `0a0b4336c23f33f551eb373212153cf30bb793019f8c19423c5db62bcb4ef23f`

```yaml
seed: 123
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
output_dir: reports/final_100k/seed-123
asset_dir: assets/final_100k/seed-123
checkpoint_dir: reports/final_100k/seed-123/checkpoints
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
- Out-of-fold FPR: 0.01875
- Method: stratified out-of-fold validation predictions (5 folds; requested 5)

| Meta-classifier feature | Logistic coefficient |
|---|---:|
| Stage 1: Exact N-gram | 0.961087 |
| Stage 2: MinHash-LSH | 1.148225 |
| Stage 3: Dense Embeddings | 0.499326 |
| Stage 4: Behavioral Probing | 0.289393 |

## Calibration Thresholds

| Stage | Optimal threshold |
|---|---:|
| Stage 1: Exact N-gram | 0.6338 |
| Stage 2: MinHash-LSH | 0.5000 |
| Stage 3: Dense Embeddings | 0.9488 |
| Stage 4: Behavioral Probing | 0.2837 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.9738 |

## Calibration Constraint Details

| Detector | Threshold | Clean validation | Contaminated validation | Allowed FP | Observed FP | Validation FPR | Validation F1 | Constraint satisfied | Method | Candidates |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| Stage 1: Exact N-gram | 0.633802816901 | 160 | 40 | 4 | 0 | 0.000000 | 0.787879 | True | fixed detector; validation score calibration | 29 |
| Stage 2: MinHash-LSH | 0.5 | 160 | 40 | 4 | 2 | 0.012500 | 0.622951 | True | fixed detector; validation score calibration | 154 |
| Stage 3: Dense Embeddings | 0.948835074902 | 160 | 40 | 4 | 1 | 0.006250 | 0.509091 | True | fixed detector; validation score calibration | 201 |
| Stage 4: Behavioral Probing | 0.283663142429 | 160 | 40 | 4 | 2 | 0.012500 | 0.133333 | True | fixed detector; validation score calibration | 201 |
| Data Funnel (Strictly Calibrated) | 1.11711711712 | 160 | 40 | 4 | 0 | 0.000000 | 0.787879 | True | validation calibration of max(stage1/threshold1, stage2/threshold2) | 146 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.973842253771 | 160 | 40 | 4 | 3 | 0.018750 | 0.634921 | True | stratified out-of-fold validation predictions (5 folds; requested 5) | 201 |

## Held-Out Test Metrics

| Pipeline | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 1.0000 | 0.6167 | 0.7629 | 0.0000 | 0.9667 | 0.9067 |
| Stage 2: MinHash-LSH | 0.8060 | 0.4500 | 0.5775 | 0.0271 | 0.9651 | 0.8523 |
| Stage 3: Dense Embeddings | 0.9722 | 0.2917 | 0.4487 | 0.0021 | 0.8839 | 0.7245 |
| Stage 4: Behavioral Probing | 0.6667 | 0.0167 | 0.0325 | 0.0021 | 0.6096 | 0.3212 |
| Data Funnel (Stage 1 + Stage 2) | 0.8539 | 0.6333 | 0.7273 | 0.0271 | 0.9767 | 0.9128 |
| Data Funnel (Strictly Calibrated) | 1.0000 | 0.6000 | 0.7500 | 0.0000 | 0.9767 | 0.9128 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.9474 | 0.4500 | 0.6102 | 0.0063 | 0.9608 | 0.8622 |

## Leak-Type Recall Matrix

| Pipeline | exact | buried | noisy | paraphrased | clean FPR |
|---|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 1.0000 | 1.0000 | 0.0667 | 0.4000 | 0.0000 |
| Stage 2: MinHash-LSH | 0.9667 | 0.6667 | 0.0667 | 0.1000 | 0.0271 |
| Stage 3: Dense Embeddings | 0.9333 | 0.2000 | 0.0000 | 0.0333 | 0.0021 |
| Stage 4: Behavioral Probing | 0.0333 | 0.0000 | 0.0000 | 0.0333 | 0.0021 |
| Data Funnel (Stage 1 + Stage 2) | 1.0000 | 1.0000 | 0.1000 | 0.4333 | 0.0271 |
| Data Funnel (Strictly Calibrated) | 1.0000 | 1.0000 | 0.0333 | 0.3667 | 0.0000 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.9667 | 0.7000 | 0.0333 | 0.1000 | 0.0063 |

## Error Analysis

- False positives: 3
- False negatives: 66

### False Positives by Subject

| Subject | Count |
|---|---:|
| moral_scenarios | 3 |

### False Negatives by Subject

| Subject | Count |
|---|---:|
| high_school_psychology | 6 |
| professional_law | 5 |
| philosophy | 4 |
| computer_security | 4 |
| electrical_engineering | 3 |
| virology | 3 |
| professional_psychology | 3 |
| high_school_geography | 3 |
| prehistory | 2 |
| nutrition | 2 |
| human_sexuality | 2 |
| high_school_physics | 2 |
| high_school_world_history | 2 |
| high_school_chemistry | 2 |
| moral_disputes | 2 |
| security_studies | 2 |
| high_school_mathematics | 2 |
| college_physics | 2 |
| sociology | 1 |
| high_school_european_history | 1 |
| world_religions | 1 |
| moral_scenarios | 1 |
| abstract_algebra | 1 |
| machine_learning | 1 |
| astronomy | 1 |
| professional_medicine | 1 |
| high_school_government_and_politics | 1 |
| professional_accounting | 1 |
| public_relations | 1 |
| miscellaneous | 1 |
| conceptual_physics | 1 |
| high_school_us_history | 1 |
| high_school_macroeconomics | 1 |

## LSH Scaling Benchmark

| Corpus docs | Windows | LSH build (s) | Brute build (s) | LSH mean/median/p95 ms | Brute mean/median/p95 ms | LSH QPS | Candidate reduction | Mean unique candidates | Empty candidate rate | Full retrieval recall | LSH-bucket recall | Peak RSS (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 7189 | 1.86 | 0.22 | 9.7857/6.8882/30.4569 | 8.8604/5.8657/19.0161 | 102.19 | 0.994569 | 39.0 | 0.130000 | 1.000000 | 0.140000 | 1.73 |
| 5000 | 35822 | 8.89 | 1.07 | 57.5934/39.4401/177.7864 | 44.9782/29.9817/99.7649 | 17.36 | 0.994472 | 198.0 | 0.070000 | 1.000000 | 0.080000 | 1.90 |
| 10000 | 72364 | 18.04 | 2.19 | 155.3273/107.5905/481.3986 | 91.9117/61.8163/202.1518 | 6.44 | 0.994548 | 394.5 | 0.050000 | 1.000000 | 0.100000 | 2.10 |
| 25000 | 182243 | 45.78 | 5.50 | 408.8129/282.9141/1262.9363 | 228.6305/154.8228/503.9822 | 2.45 | 0.994539 | 995.3 | 0.010000 | 1.000000 | 0.120000 | 2.55 |
| 50000 | 364804 | 92.25 | 10.90 | 1479.5849/1012.2783/4588.5468 | 460.0534/311.3459/1009.0202 | 0.68 | 0.994502 | 2005.8 | 0.000000 | 1.000000 | 0.280000 | 3.82 |
| 100000 | 729577 | 184.82 | 22.26 | 1443.0929/992.6991/4452.2643 | 904.5138/614.9201/1984.5092 | 0.69 | 0.994526 | 3993.5 | 0.000000 | 1.000000 | 0.330000 | 6.00 |

## Benchmark Accuracy Impact

| Model | Raw MMLU | Contaminated subset | Decontaminated clean | Inflation delta |
|---|---:|---:|---:|---:|
| Clean Base Model | 0.5050 | 0.4833 | 0.5101 | -0.0268 |
| LoRA-Contaminated Model | 0.5433 | 0.7500 | 0.5304 | 0.2196 |

## Resource Measurements

- Peak process RSS: 6.32 GiB
- Final RSS: 5.30 GiB
- Total elapsed: 3318.0 seconds

| Stage | Elapsed (s) |
|---|---:|
| dataset | 21.20 |
| stage1 | 16.98 |
| stage2 | 2151.55 |
| stage3 | 433.99 |
| stage4 | 688.94 |
