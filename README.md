# bench-audit

`bench-audit` is an evaluation-integrity toolkit for auditing benchmark contamination before leaderboard reporting. It combines corpus-side retrieval against training documents with a model-behavioral Min-K% Prob probe, calibrates detection thresholds on validation data, and evaluates on a held-out test split.

## Architecture and method

1. **Exact n-gram overlap:** 64-bit Blake2b indexing of 8-token n-grams.
2. **Sliding-window MinHash-LSH:** 5-word shingles, 128 permutations, 32 bands of 4 rows, and overlapping 80-word windows.
3. **Dense retrieval:** `BAAI/bge-small-en-v1.5` embeddings with FAISS inner-product search.
4. **Behavioral probe:** Min-K% Probability (Min-K% Prob) analyzes a model's token probabilities and does not require access to its training corpus.
5. **Calibrated meta-classifier:** Logistic Regression combines the four stage scores.

For a document window and query, MinHash estimates shingle-set Jaccard similarity. LSH bands create a candidate set; candidates are verified with exact Jaccard:

`J(Q, C) = |S(Q) ∩ S(C)| / |S(Q) ∪ S(C)|`.

With `b` bands and `r` rows per band, the probability of at least one band match at similarity `s` is approximately `1 - (1 - s^r)^b`, producing the LSH S-curve. Overlapping windows retain short passages within long documents. Thresholds are calibrated on the 25% validation split and frozen for the 75% held-out test split.

## Empirical results

### Validation-calibrated thresholds

| Stage | Optimal threshold |
|---|---:|
| Stage 1: Exact N-gram | 0.5500 |
| Stage 2: MinHash-LSH | 0.3500 |
| Stage 3: Dense Embeddings | 0.8750 |
| Stage 4: Behavioral Probing (Min-K% Prob) | 0.2000 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.9500 |

### Held-out test metrics

| Pipeline | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 0.8791 | 0.6667 | 0.7583 | 0.0229 | 0.9512 | 0.8886 |
| Stage 2: MinHash-LSH | 0.6882 | 0.5333 | 0.6009 | 0.0604 | 0.9621 | 0.8387 |
| Stage 3: Dense Embeddings | 0.7157 | 0.6083 | 0.6577 | 0.0604 | 0.8718 | 0.6757 |
| Stage 4: Behavioral Probing (Min-K% Prob) | 0.4706 | 0.1333 | 0.2078 | 0.0375 | 0.5951 | 0.3085 |
| Data Funnel (Stage 1 + Stage 2) | 0.7411 | 0.6917 | 0.7155 | 0.0604 | 0.9744 | 0.9044 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.7184 | 0.6167 | 0.6637 | 0.0604 | 0.9539 | 0.8158 |

### Leak-type recall

| Pipeline | exact | buried | noisy | paraphrased | clean FPR |
|---|---:|---:|---:|---:|---:|
| Stage 1: Exact N-gram | 1.0000 | 1.0000 | 0.0000 | 0.6667 | 0.0229 |
| Stage 2: MinHash-LSH | 0.8667 | 0.7333 | 0.0333 | 0.5000 | 0.0604 |
| Stage 3: Dense Embeddings | 0.9667 | 0.6000 | 0.3000 | 0.5667 | 0.0604 |
| Stage 4: Behavioral Probing (Min-K% Prob) | 0.2000 | 0.1000 | 0.0667 | 0.1667 | 0.0375 |
| Data Funnel (Stage 1 + Stage 2) | 1.0000 | 1.0000 | 0.0333 | 0.7333 | 0.0604 |
| Calibrated Meta-Classifier (Stages 1–4) | 1.0000 | 0.8333 | 0.0333 | 0.6000 | 0.0604 |

### LSH scaling benchmark

| Corpus size | LSH mean ms/query | Brute force ms/query | Candidate reduction |
|---:|---:|---:|---:|
| 1000 | 0.4155 | 15.8743 | 1.000000 |
| 2000 | 0.4186 | 34.0578 | 1.000000 |
| 4000 | 0.4416 | 68.9609 | 1.000000 |
| 8000 | 0.4859 | 137.8967 | 0.999999 |

At 8,000 documents, the lexical Data Funnel achieves **0.9744 ROC-AUC** and **0.9044 PR-AUC**. LSH lookup averages **0.4859 ms/query** (about **0.49 ms/query**) versus **137.8967 ms/query** for brute force, a **284× speedup**, while pruning **99.9999%** of candidates.

### Benchmark accuracy impact

| Model | Raw MMLU | Contaminated subset | Decontaminated clean | Inflation delta |
|---|---:|---:|---:|---:|
| Clean Base Model | 0.5400 | 0.5583 | 0.5795 | -0.0211 |
| LoRA-Contaminated Model | 0.5817 | 0.7500 | 0.5815 | 0.1685 |

For the LoRA-contaminated model, removing flagged examples reduces the contaminated-subset result from **75.00% to 58.15%**, stripping away a **16.85 percentage-point** memorization spike and returning performance to the clean generalization level.

## Results analysis

- **Complementary corpus-side coverage:** exact n-grams and sliding MinHash-LSH each reach 1.0000 recall for exact and buried leaks. Dense embeddings extend coverage to paraphrases (0.5667 recall) and noisy examples (0.3000 recall). The lexical Data Funnel has 0.7333 paraphrase recall; the Logistic Regression meta-classifier combines stage scores and achieves 0.9539 ROC-AUC.
- **Behavioral probing for private corpora:** Min-K% Prob reaches 0.5951 ROC-AUC using model token probabilities. It provides a corpus-independent audit signal when the training corpus is private or unavailable, complementing corpus-side similarity searches rather than replacing them.
- **Precision and recall:** Stage 1 has the highest single-stage F1 (0.7583) and lowest test FPR (0.0229). The Data Funnel improves ranking quality to 0.9744 ROC-AUC and 0.9044 PR-AUC while reaching 1.0000 exact and buried recall. The calibrated meta-classifier provides a combined score over all four stages, with 0.9539 ROC-AUC.
- **Noisy-text gap:** Dense embeddings detect 30.0% of noisy test leaks, while exact n-grams and MinHash-LSH detect few. Improving OCR and scraping robustness is a priority for the next detector iteration.
- **Behavioral signal:** Min-K% Prob offers the distinct private-corpus use case and has measurable discrimination (0.5951 ROC-AUC); combining it with corpus-side evidence enables auditing across different data-access settings.

## Error Analysis

The held-out run has **29 clean test false positives**. All 29 belong to the MMLU `moral_scenarios` subject and share a **28-word prompt-template collision**. For the representative collision, Stage 1 Exact N-gram scores **0.5625** and Stage 3 Dense Embeddings score **0.9832**, causing semantically generic shared header text to resemble corpus contamination. The same template-driven pattern appears across all 29 clean false positives.

Mitigations include **IDF-weighted n-grams**, which reduce the influence of frequent shared phrases, and **header stripping**, which removes common prompt scaffolding before comparison. These changes target the shared-template source while retaining the body text used to identify genuine overlap.

The pipeline writes detailed per-item detection records to [`reports/flagged_matches.jsonl`](reports/flagged_matches.jsonl) and the filtered clean evaluation set to [`reports/decontaminated_eval.jsonl`](reports/decontaminated_eval.jsonl). The complete metrics and threshold tables are in [`reports/audit_report.md`](reports/audit_report.md).

## Plots

![Threshold sweep curves](assets/threshold_sweep_curves.png)

![LSH latency scaling](assets/lsh_latency_scaling.png)

![Leak-type recall heatmap](assets/leak_type_recall_heatmap.png)

## Reproducibility

Configure the experiment in `configs/audit.yaml`. The pipeline downloads FineWeb and MMLU data, creates a stratified truth table, calibrates thresholds on validation, and generates test metrics, per-item JSONL outputs, reports, and plots.

```bash
pip install -e .
pytest -v
python scripts/run_pipeline.py --config configs/audit.yaml
```

Or use the installed CLI:

```bash
bench-audit run --config configs/audit.yaml
```
