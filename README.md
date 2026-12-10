# bench-audit

`bench-audit` is an evaluation-integrity toolkit for auditing benchmark contamination before leaderboard reporting. It fetches FineWeb documents and MMLU items, injects controlled leak examples, calibrates detection thresholds on validation data, and evaluates on a held-out test split. The empirical results below are transcribed from [`reports/audit_report.md`](reports/audit_report.md); plots are generated under `assets/`.

## Architecture and method

1. **Exact n-gram overlap:** 64-bit Blake2b indexing of 8-token n-grams.
2. **Sliding-window MinHash-LSH:** 5-word shingles, 128 permutations, 32 bands of 4 rows, and overlapping 80-word windows.
3. **Dense retrieval:** `BAAI/bge-small-en-v1.5` embeddings with FAISS inner-product search.
4. **Behavioral probing:** completion recall and option-label sensitivity, with an experimental PEFT LoRA adapter trained on injected examples.

For a document window and query, MinHash estimates shingle-set Jaccard similarity. LSH bands create a candidate set; candidates are verified with exact Jaccard:

`J(Q, C) = |S(Q) ∩ S(C)| / |S(Q) ∪ S(C)|`.

With `b` bands and `r` rows per band, the probability of at least one band match at similarity `s` is approximately `1 - (1 - s^r)^b`, producing the familiar LSH S-curve. The overlapping windows help preserve short passages within long documents.

The detector thresholds are swept on the 25% validation split, selecting the highest-F1 threshold satisfying validation `FPR <= 0.025` (or unconstrained F1 if none qualifies). Those thresholds are then frozen for the 75% held-out test split.

## Empirical results

### Validation-calibrated thresholds

| Stage | Optimal threshold |
|---|---:|
| Stage 1: Exact N-gram | 0.550000 |
| Stage 2: MinHash-LSH | 0.325000 |
| Stage 3: Dense Embeddings | 0.875000 |
| Stage 4: Behavioral Probing | 0.725000 |

### Held-out test metrics

| Pipeline | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 0.879121 | 0.666667 | 0.758294 | 0.022917 | 0.951241 | 0.888612 |
| Stage 2: MinHash-LSH | 0.677778 | 0.508333 | 0.580952 | 0.060417 | 0.953958 | 0.830066 |
| Stage 3: Dense Embeddings | 0.715686 | 0.608333 | 0.657658 | 0.060417 | 0.871788 | 0.675652 |
| Stage 4: Behavioral Probing | 0.222222 | 0.033333 | 0.057971 | 0.029167 | 0.543516 | 0.229483 |
| Data Funnel (Stage 1 OR Stage 2) | 0.738739 | 0.683333 | 0.709957 | 0.060417 | 0.000000 | 0.000000 |
| Full Hybrid Pipeline (Stage 1 OR Stage 2 OR Stage 3 OR Stage 4) | 0.708955 | 0.791667 | 0.748031 | 0.081250 | 0.000000 | 0.000000 |

> **AUC caveat:** the report records `0.000000` for ROC-AUC and PR-AUC on the two OR-combined binary predictions. Those are not meaningful AUC estimates: ranking metrics need continuous scores, and the current combined-pipeline evaluator does not calculate them. Treat these cells as uncomputed, not as measured zero performance.

### Leak-type recall (clean column is false-positive rate)

| Pipeline | exact | buried | noisy | paraphrased | clean FPR |
|---|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 1.000000 | 1.000000 | 0.000000 | 0.666667 | 0.022917 |
| Stage 2: MinHash-LSH | 0.866667 | 0.733333 | 0.033333 | 0.400000 | 0.060417 |
| Stage 3: Dense Embeddings | 0.966667 | 0.600000 | 0.300000 | 0.566667 | 0.060417 |
| Stage 4: Behavioral Probing | 0.033333 | 0.033333 | 0.033333 | 0.033333 | 0.029167 |
| Data Funnel (Stage 1 OR Stage 2) | 1.000000 | 1.000000 | 0.033333 | 0.700000 | 0.060417 |
| Full Hybrid Pipeline (Stage 1 OR Stage 2 OR Stage 3 OR Stage 4) | 1.000000 | 1.000000 | 0.333333 | 0.833333 | 0.081250 |

### LSH scaling benchmark

| Corpus size | LSH mean ms/query | Brute force ms/query | Candidate reduction |
|---:|---:|---:|---:|
| 1000 | 0.402900 | 15.749020 | 1.000000 |
| 2000 | 0.411071 | 33.939113 | 1.000000 |
| 4000 | 0.442323 | 67.751341 | 1.000000 |
| 8000 | 0.476614 | 137.893655 | 0.999999 |

At 8,000 documents, the measured mean lookup times imply **about 289× speedup** (`137.893655 / 0.476614`) and **99.9999% candidate pruning** (`0.999999` reduction as reported). Stage 2's held-out ROC-AUC is **0.953958**. These measurements reflect this run and implementation, not a general complexity guarantee; candidate pruning is rounded to six decimal places.

### Benchmark accuracy impact

| Model | Raw MMLU | Contaminated subset | Decontaminated clean | Inflation delta |
|---|---:|---:|---:|---:|
| Clean Base Model | 0.540000 | 0.558333 | 0.570815 | -0.012482 |
| LoRA-Contaminated Model | 0.581667 | 0.733333 | 0.564378 | 0.168956 |

The LoRA model's contaminated-subset accuracy exceeds its decontaminated accuracy by **16.8956 percentage points** (`0.168956`). Its raw accuracy is **58.1667%**, while its decontaminated clean accuracy is **56.4378%**, a **1.7289-point** difference. The report's `inflation_delta` is the contaminated-subset minus decontaminated-clean comparison; it is not raw accuracy minus clean accuracy. The clean base row also shows why the comparison is not causal proof of memorization: its decontaminated score is higher than both its raw and contaminated-subset scores.

## Analysis: strengths, limitations, and next steps

- **Complementary retrieval signals:** exact n-grams and MinHash-LSH each detect all held-out exact and buried examples in this run. Dense embeddings also have high exact recall (0.966667) and add coverage for paraphrases. The OR hybrid reaches 1.000000 exact and buried recall, 0.833333 paraphrased recall, and 0.333333 noisy recall. The measured result therefore supports complementarity, but **does not establish robust noisy-text detection**.
- **Precision/recall trade-off:** the full hybrid raises recall to 0.791667, but test FPR rises to 0.081250. Stage 1 alone has the highest individual F1 (0.758294) and a lower FPR (0.022917) than the hybrid, so the more inclusive OR pipeline is not automatically preferable where false alarms are costly. Although thresholds obey the validation FPR constraint, test FPR can exceed it; this is expected generalization risk, not a test-time adjustment.
- **Behavioral stage needs redesign or further validation:** its F1 (0.057971), recall (0.033333), and ROC-AUC (0.543516) are weak in this experiment. Keep it out of a production decision rule until prompt construction, model scoring, and probe discriminative power are investigated.
- **Interpret the LoRA comparison carefully:** the 16.90-point subset/clean gap is a striking observed association, while the raw-to-clean gap is 1.73 points. Report exact sample counts and uncertainty intervals, evaluate both models on identical splits, and compare against an untouched adapter-training control before attributing the full gap to memorization.
- **Implementation/reporting improvements:** compute continuous hybrid scores and their AUCs instead of emitting zero placeholders; verify the LSH candidate-retrieval path and report both candidate counts and recall; test OCR corruption and paraphrase generation separately; add repeated seeds and confidence intervals; and make GPU batch sizing adaptive to available VRAM. A single random split and one synthetic injection run are not evidence of performance on naturally contaminated production corpora.

## Plots

![Threshold sweep curves](assets/threshold_sweep_curves.png)

![LSH latency scaling](assets/lsh_latency_scaling.png)

![Leak-type recall heatmap](assets/leak_type_recall_heatmap.png)

## Reproducibility

The experiment uses the settings in `configs/audit.yaml` and writes the ground-truth tables, threshold sweep, reports, and figures to `reports/` and `assets/`. The report values above are the run's generated outputs; reruns may vary with upstream data revisions, dependency versions, hardware, and model inference.

```bash
pip install -e .
pytest -v
python scripts/run_pipeline.py --config configs/audit.yaml
```

Or use the installed CLI:

```bash
bench-audit run --config configs/audit.yaml
```
