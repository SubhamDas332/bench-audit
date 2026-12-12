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
output_dir: reports/100k
asset_dir: assets/100k
checkpoint_dir: reports/100k/checkpoints
lsh_benchmark_sizes: [1000, 5000, 10000, 25000, 50000, 100000]
lsh_benchmark_query_count: 8
progress_interval: 1000
```

## Calibration Thresholds

| Stage | Optimal threshold |
|---|---:|
| Stage 1: Exact N-gram | 0.5500 |
| Stage 2: MinHash-LSH | 0.3500 |
| Stage 3: Dense Embeddings | 0.9250 |
| Stage 4: Behavioral Probing | 0.2250 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.2200 |

## Held-Out Test Metrics

| Pipeline | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 0.8750 | 0.6417 | 0.7404 | 0.0229 | 0.9459 | 0.8781 |
| Stage 2: MinHash-LSH | 0.6848 | 0.5250 | 0.5943 | 0.0604 | 0.9596 | 0.8358 |
| Stage 3: Dense Embeddings | 0.5735 | 0.3250 | 0.4149 | 0.0604 | 0.8310 | 0.6451 |
| Stage 4: Behavioral Probing | 0.5200 | 0.1083 | 0.1793 | 0.0250 | 0.5882 | 0.2898 |
| Data Funnel (Stage 1 + Stage 2) | 0.7387 | 0.6833 | 0.7100 | 0.0604 | 0.9716 | 0.8997 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.7070 | 0.9250 | 0.8014 | 0.0958 | 0.9493 | 0.8381 |

## Leak-Type Recall Matrix

| Pipeline | exact | buried | noisy | paraphrased | clean FPR |
|---|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 1.0000 | 1.0000 | 0.0000 | 0.5667 | 0.0229 |
| Stage 2: MinHash-LSH | 0.8667 | 0.7333 | 0.0667 | 0.4333 | 0.0604 |
| Stage 3: Dense Embeddings | 0.8333 | 0.3000 | 0.0333 | 0.1333 | 0.0604 |
| Stage 4: Behavioral Probing | 0.1667 | 0.0667 | 0.0667 | 0.1333 | 0.0250 |
| Data Funnel (Stage 1 + Stage 2) | 1.0000 | 1.0000 | 0.0667 | 0.6667 | 0.0604 |
| Calibrated Meta-Classifier (Stages 1–4) | 1.0000 | 1.0000 | 0.7333 | 0.9667 | 0.0958 |

## LSH Scaling Benchmark

| Corpus docs | Windows | LSH build (s) | Brute build (s) | LSH ms/query | Brute-force ms/query | Candidate reduction | Full retrieval recall | LSH-bucket recall | Peak RSS (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 7195 | 3.44 | 0.41 | 56.0638 | 27.0429 | 0.995952 | 1.000000 | 0.125000 | 1.66 |
| 5000 | 35831 | 16.23 | 1.96 | 429.5163 | 110.2089 | 0.995440 | 1.000000 | 0.125000 | 1.67 |
| 10000 | 72393 | 32.81 | 3.96 | 908.9810 | 232.7783 | 0.995505 | 1.000000 | 0.125000 | 1.78 |
| 25000 | 182276 | 83.26 | 10.00 | 4944.7339 | 580.5388 | 0.995537 | 1.000000 | 0.125000 | 2.32 |
| 50000 | 364770 | 168.32 | 19.91 | 9825.6396 | 1157.7977 | 0.995483 | 1.000000 | 0.083333 | 3.20 |
| 100000 | 729613 | 339.02 | 39.93 | 19814.5261 | 2306.1026 | 0.995498 | 1.000000 | 0.500000 | 4.94 |

## Benchmark Accuracy Impact

| Model | Raw MMLU | Contaminated subset | Decontaminated clean | Inflation delta |
|---|---:|---:|---:|---:|
| Clean Base Model | 0.5400 | 0.5583 | 0.5688 | -0.0105 |
| LoRA-Contaminated Model | 0.5783 | 0.7500 | 0.5688 | 0.1812 |

## Resource Measurements

- Peak process RSS: 7.01 GiB
- Final RSS: 4.83 GiB
- Total elapsed: 16830.2 seconds

| Stage | Elapsed (s) |
|---|---:|
| dataset | 23.89 |
| stage1 | 30.70 |
| stage2 | 14996.20 |
| stage3 | 518.83 |
| stage4 | 1256.87 |
