# Benchmark Contamination Audit Report

## Calibration Thresholds

| Stage | Optimal threshold |
|---|---:|
| Stage 1: Exact N-gram | 0.5500 |
| Stage 2: MinHash-LSH | 0.3500 |
| Stage 3: Dense Embeddings | 0.8750 |
| Stage 4: Behavioral Probing | 0.2000 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.9500 |

## Held-Out Test Metrics

| Pipeline | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 0.8791 | 0.6667 | 0.7583 | 0.0229 | 0.9512 | 0.8886 |
| Stage 2: MinHash-LSH | 0.6882 | 0.5333 | 0.6009 | 0.0604 | 0.9621 | 0.8387 |
| Stage 3: Dense Embeddings | 0.7157 | 0.6083 | 0.6577 | 0.0604 | 0.8718 | 0.6757 |
| Stage 4: Behavioral Probing | 0.4706 | 0.1333 | 0.2078 | 0.0375 | 0.5951 | 0.3085 |
| Data Funnel (Stage 1 + Stage 2) | 0.7411 | 0.6917 | 0.7155 | 0.0604 | 0.9744 | 0.9044 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.7184 | 0.6167 | 0.6637 | 0.0604 | 0.9539 | 0.8158 |

## Leak-Type Recall Matrix

| Pipeline | exact | buried | noisy | paraphrased | clean FPR |
|---|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 1.0000 | 1.0000 | 0.0000 | 0.6667 | 0.0229 |
| Stage 2: MinHash-LSH | 0.8667 | 0.7333 | 0.0333 | 0.5000 | 0.0604 |
| Stage 3: Dense Embeddings | 0.9667 | 0.6000 | 0.3000 | 0.5667 | 0.0604 |
| Stage 4: Behavioral Probing | 0.2000 | 0.1000 | 0.0667 | 0.1667 | 0.0375 |
| Data Funnel (Stage 1 + Stage 2) | 1.0000 | 1.0000 | 0.0333 | 0.7333 | 0.0604 |
| Calibrated Meta-Classifier (Stages 1–4) | 1.0000 | 0.8333 | 0.0333 | 0.6000 | 0.0604 |

## LSH Scaling Benchmark

| Corpus size | LSH mean ms/query | Brute force ms/query | Candidate reduction |
|---:|---:|---:|---:|
| 1000 | 0.4155 | 15.8743 | 1.000000 |
| 2000 | 0.4186 | 34.0578 | 1.000000 |
| 4000 | 0.4416 | 68.9609 | 1.000000 |
| 8000 | 0.4859 | 137.8967 | 0.999999 |

## Benchmark Accuracy Impact

| Model | Raw MMLU | Contaminated subset | Decontaminated clean | Inflation delta |
|---|---:|---:|---:|---:|
| Clean Base Model | 0.5400 | 0.5583 | 0.5795 | -0.0211 |
| LoRA-Contaminated Model | 0.5817 | 0.7500 | 0.5815 | 0.1685 |
