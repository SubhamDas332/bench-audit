# bench-audit

`bench-audit` is an evaluation-integrity toolkit for auditing benchmark contamination before leaderboard reporting. It combines corpus-side retrieval against training documents with a model-behavioral Min-K% Prob probe, calibrates detection thresholds on validation data, and evaluates on a held-out test split.

## Architecture and method

1. **Exact n-gram overlap:** 64-bit Blake2b indexing of 8-token n-grams.
2. **Sliding-window MinHash-LSH:** 3-word shingles, 128 permutations, 64 bands of 1 rows, and overlapping 80-word windows.
3. **Dense retrieval:** `BAAI/bge-small-en-v1.5` embeddings with FAISS inner-product search.
4. **Behavioral probe:** Min-K% Probability (Min-K% Prob) analyzes a model's token probabilities and does not require access to its training corpus.
5. **Calibrated meta-classifier:** Logistic Regression combines the four stage scores.

For a document window and query, MinHash estimates shingle-set Jaccard similarity. LSH bands create a candidate set; candidates are verified with exact Jaccard:

`J(Q, C) = |S(Q) ∩ S(C)| / |S(Q) ∪ S(C)|`.

With `b` bands and `r` rows per band, the probability of at least one band match at similarity `s` is approximately `1 - (1 - s^r)^b`, producing the LSH S-curve. Overlapping windows retain short passages within long documents. Thresholds are calibrated on the 25% validation split and frozen for the 75% held-out test split.
The logistic meta-classifier uses stratified out-of-fold predictions on the validation partition before a final validation-only fit; the held-out test partition is not used for threshold selection.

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

Configure the 8k experiment in `configs/audit.yaml` or the 100k experiment in `configs/audit_100k.yaml`. The two configurations write to distinct `reports/8k` / `assets/8k` and `reports/100k` / `assets/100k` directories. Dataset and stage checkpoints live under each configured checkpoint directory; rerunning the same configuration reuses completed checkpoints.

```bash
pip install -e .
pytest -v
python scripts/run_pipeline.py --config configs/audit.yaml
```

Or use the installed CLI:

```bash
bench-audit run --config configs/audit.yaml
```

Run a resource-bounded local smoke test or Stage 2 profiling before a remote experiment:

```bash
python scripts/run_pipeline.py --config configs/audit_smoke.yaml
python scripts/profile_stage2.py --corpus-size 1000 --queries 20 \
  --output reports/stage2_profile_smoke.json
```

The profiler reports exact, pure-LSH and hybrid mode latency plus cProfile hotspots and an exact brute-force comparison. A local 1,000-document smoke profile measured exact retrieval at 0.724 ms/query and hybrid retrieval at 1.095 ms/query. These are local synthetic-window measurements, not remote 100k throughput claims.

Multi-seed runs use isolated report, asset and checkpoint directories:

```bash
python scripts/run_multiseed.py --config configs/audit_100k.yaml --seeds 42,123,2026
```

## 100k scaling and memory design

The original 100k attempts and their exact environment evidence are preserved in [`experiments/100k_before_optimization/`](experiments/100k_before_optimization/): both completed Stage 1, and the second ended with signal 9 after 7:41.85 at 28,858,156 KiB maximum RSS. The original config, GPU and system-memory capture, and commit ID remain unchanged.

The optimized Stage 2 index stores sorted `uint64` shingle postings, `uint32` window IDs, compact sorted band keys/postings, and per-window shingle counts. It no longer retains Python sets for every window, duplicate window text, or a Python dictionary of set-valued exact postings. MinHash modular multiplication now performs overflow-safe arithmetic modulo `2^61 - 1`. Stage 1 also uses a sorted NumPy hash array rather than Python posting lists, and the embedding stage encodes bounded batches directly into FAISS without retaining all window strings or a second corpus-sized embedding array.

The scaling benchmark uses the same normalized sliding windows and shingle hashes for the indexed detector and exact brute-force reference. It reports separate build times, mean query latency, candidate pruning over the **union of LSH-bucket and exact-shingle candidates**, full retrieval recall against brute-force best windows, LSH-bucket-only recall, and peak RSS. To avoid retaining multiple large indexes at once, the benchmark builds and queries a compact brute-force window array, releases it, and then builds the LSH index. The 100k config benchmarks 1k, 5k, 10k, 25k, 50k, and 100k documents with 100 deterministic MMLU queries.

### Ubuntu GPU server commands

Run these commands from the cloned repository after pushing the changes:

```bash
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev build-essential time
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .
```

Verify the environment and tests before starting the long run:

```bash
nvidia-smi
free -h
python --version
python -c "import torch; print('torch', torch.__version__, 'CUDA available:', torch.cuda.is_available())"
python -m pytest -v
python -c "from bench_audit.config import AuditConfig; c=AuditConfig.from_yaml('configs/audit_100k.yaml'); print(c)"
```

Start the 100k experiment with a persistent timestamped log and process ID:

```bash
mkdir -p logs reports/100k assets/100k
export HF_HOME="$PWD/.hf_cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN_TAG=$(date -u +%Y%m%dT%H%M%SZ)
LOG="logs/100k-${RUN_TAG}.log"
echo "$LOG" > logs/100k.latest
nohup /usr/bin/time -v .venv/bin/python -u scripts/run_pipeline.py \
  --config configs/audit_100k.yaml > "$LOG" 2>&1 &
echo $! > logs/100k.pid
echo "PID $(cat logs/100k.pid), log $LOG"
```

Monitor the run from another SSH session:

```bash
cd ~/bench-audit
tail -f "$(cat logs/100k.latest)"
```

In another terminal, monitor process RSS, host memory, and GPU memory:

```bash
PID=$(cat logs/100k.pid)
watch -n 10 "ps -p $PID -o pid,etime,%cpu,%mem,rss,cmd; free -h; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv"
```

Stage 2 emits a progress line every 1,000 documents with elapsed time, indexed windows, and RSS. After completion, inspect `reports/100k/audit_report.md` and `reports/100k/audit_report.json` for measured peak RAM, stage timings, retrieval recall, candidate reduction, and the configuration fingerprint. Resume an interrupted completed stage by rerunning the **same command and config**; dataset, stage-score, benchmark, and LoRA-adapter checkpoints are stored under `reports/100k/checkpoints/`. An incomplete Stage 2 benchmark restarts that stage while reusing the completed dataset and Stage 1 checkpoint.

The 15 GiB system-RAM ceiling is a target to verify from the remote run's resource report, not a result claimed by this local change. The full 100k experiment is intentionally not run on this workstation.

## Recalibrating completed experiments

The strict recalibration utility reuses archived Stage 1–4 continuous scores, their metadata keys, the ordered ground-truth rows, and Stage 4 per-item correctness arrays. It performs no corpus download, retrieval-index construction, embedding computation, model download, or LoRA training. It first reproduces the archived threshold/metric results, then selects thresholds over all unique validation scores plus a reject-all threshold strictly above the maximum. Feasibility is always constrained by validation FPR; held-out test FPR is measured independently.

On the machine containing `experiments/final_csr/{8k,100k}/scores/` and `reports/final_{8k,100k}/ground_truth.jsonl`, run:

```bash
python -m pip install -e .
python scripts/recalibrate.py --run both --bootstrap-replicates 2000
```

Corrected reports are written to `reports/recalibrated_8k/` and `reports/recalibrated_100k/`; figures are written to `assets/recalibrated_8k/` and `assets/recalibrated_100k/`. The item-level bootstrap intervals are conditional on each experiment's single saved seed, not estimates of between-seed uncertainty. Historical reports, predictions, and score checkpoints are read-only inputs and are not overwritten.
