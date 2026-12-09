# Benchmark Contamination Audit Report

## Calibration Thresholds

| Stage | Optimal threshold |
|---|---:|
| Stage 1: Exact N-gram | 0.550000 |
| Stage 2: MinHash-LSH | 0.325000 |
| Stage 3: Dense Embeddings | 0.875000 |
| Stage 4: Behavioral Probing | 0.600000 |

## Held-Out Test Metrics

| Pipeline | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 0.879121 | 0.666667 | 0.758294 | 0.022917 | 0.951241 | 0.888612 |
| Stage 2: MinHash-LSH | 0.677778 | 0.508333 | 0.580952 | 0.060417 | 0.953958 | 0.830066 |
| Stage 3: Dense Embeddings | 0.715686 | 0.608333 | 0.657658 | 0.060417 | 0.871788 | 0.675652 |
| Stage 4: Behavioral Probing | 0.111111 | 0.016667 | 0.028986 | 0.033333 | 0.469019 | 0.181362 |
| Data Funnel (Stage 1 OR Stage 2) | 0.738739 | 0.683333 | 0.709957 | 0.060417 | 0.000000 | 0.000000 |
| Full Hybrid Pipeline (Stage 1 OR Stage 2 OR Stage 3 OR Stage 4) | 0.678571 | 0.791667 | 0.730769 | 0.093750 | 0.000000 | 0.000000 |

## Leak-Type Recall Matrix

| Pipeline | exact | buried | noisy | paraphrased | clean FPR |
|---|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 1.000000 | 1.000000 | 0.000000 | 0.666667 | 0.022917 |
| Stage 2: MinHash-LSH | 0.866667 | 0.733333 | 0.033333 | 0.400000 | 0.060417 |
| Stage 3: Dense Embeddings | 0.966667 | 0.600000 | 0.300000 | 0.566667 | 0.060417 |
| Stage 4: Behavioral Probing | 0.033333 | 0.000000 | 0.033333 | 0.000000 | 0.033333 |
| Data Funnel (Stage 1 OR Stage 2) | 1.000000 | 1.000000 | 0.033333 | 0.700000 | 0.060417 |
| Full Hybrid Pipeline (Stage 1 OR Stage 2 OR Stage 3 OR Stage 4) | 1.000000 | 1.000000 | 0.333333 | 0.833333 | 0.093750 |

## LSH Scaling Benchmark

| Corpus size | LSH mean ms/query | Brute force ms/query | Candidate reduction |
|---:|---:|---:|---:|
| 1000 | 0.406375 | 15.745387 | 1.000000 |
| 2000 | 0.417944 | 34.034332 | 1.000000 |
| 4000 | 0.430767 | 68.285573 | 1.000000 |
| 8000 | 0.484462 | 138.902729 | 0.999999 |

## Benchmark Accuracy Impact

| Model | Raw MMLU | Contaminated subset | Decontaminated clean | Inflation delta |
|---|---:|---:|---:|---:|
| Clean Base Model | 0.546667 | 0.600000 | 0.558696 | 0.041304 |
| LoRA-Contaminated Model | 0.546667 | 0.600000 | 0.558696 | 0.041304 |
