# bench-audit

`bench-audit` is an open-source evaluation-integrity toolkit for auditing whether benchmark items are present in training corpora before leaderboard reporting. It downloads real `HuggingFaceFW/fineweb` training documents and real `cais/mmlu` test items, injects controlled contamination tiers, calibrates thresholds on a stratified validation split, and performs blind held-out evaluation.

## Architecture

1. **Exact n-gram overlap:** 64-bit Blake2b indexing of 8-token n-grams.
2. **Sliding-window MinHash-LSH:** 5-word shingles, 128 permutations, 32 bands, and 80-word overlapping windows.
3. **Dense retrieval:** `BAAI/bge-small-en-v1.5` embeddings and exact FAISS inner-product search.
4. **Behavioral probing:** completion recall, option-label sensitivity, and a controlled PEFT LoRA contamination adapter.

Calibration uses only the 25% validation split and freezes thresholds before held-out test evaluation.

## Methodology

### Sliding-window MinHash-LSH

Each document is split into overlapping 80-word windows. Five-word shingles are hashed by 128 universal minhash permutations. The resulting signature is divided into 32 bands of four rows. A one-band collision is an LSH candidate; candidate-only exact Jaccard is then computed as

`J(Q, C) = |S(Q) intersection S(C)| / |S(Q) union S(C)|`.

The banding S-curve makes candidate recall increase rapidly around the target similarity. This implementation retains exact shingle verification, so the indexed similarity estimate is never reported as an unverified match.

### Threshold calibration

Each stage sweeps thresholds from 0.05 through 0.95. The held-out split is never consulted during calibration. The selected threshold is the validation-F1 maximum satisfying `FPR <= 0.025`; if no threshold satisfies the constraint, selection falls back to unconstrained validation-F1 maximization.

### Behavioral probing

The behavioral stage compares base-model recall and label sensitivity with a PEFT LoRA adapter trained exclusively on controlled contaminated examples. Probe scores combine ROUGE-L completion recall with prior-normalized cyclic-option label sensitivity.

### Reproducibility

Set seeds from `configs/audit.yaml`, stream real FineWeb documents, deterministically shuffle and sample MMLU test items, and write ground truth plus reports only from executed code. A 10 GB GPU can run with bfloat16/float16 and batched CPU fallback.

## Run

```bash
pip install -e .
pytest -v
python scripts/run_pipeline.py --config configs/audit.yaml
```

Or:

```bash
bench-audit run --config configs/audit.yaml
```

## Outputs

After execution, see `reports/`, and charts in `assets/`. This README is populated with exact generated values after the reproducible pipeline run.

![Threshold sweep curves](assets/threshold_sweep_curves.png)

![LSH latency scaling](assets/lsh_latency_scaling.png)

![Leak-type recall heatmap](assets/leak_type_recall_heatmap.png)
