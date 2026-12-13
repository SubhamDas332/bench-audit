# Strict Recalibration — 8k

This report reuses archived continuous stage scores and per-item model correctness arrays. No corpus, retrieval index, embedding, language model, or adapter was rebuilt.

## Artifact validation and historical reproduction

- Archived report reproduction maximum absolute metric difference: 0
- Checkpoint identity validation: all four metadata keys match stage, archived config, corpus SHA-256, and fingerprint of ordered formatted evaluation texts
- Score-to-example ordering: truth item_id is exactly 0..799; checkpoint arrays each have shape (800,)
- Corpus fingerprint source: archived run report; raw corpus is not present locally, so the corpus fingerprint could not be recomputed from source documents
- Historical meta threshold: 0.95
- Historical meta calibration FPR: 0.025000
- Historical unconstrained fallback used: False

## Strict validation calibration

| Detector | Threshold | Clean val | Injected val | FP allowed | FP observed | Calibration FPR | Calibration F1 | Constraint | Method | Candidates |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| Stage 1: Exact N-gram | 0.5625 | 160 | 40 | 4 | 1 | 0.006250 | 0.861111 | True | fixed detector continuous scores; direct validation calibration | 27 |
| Stage 2: MinHash-LSH | 0.373205741627 | 160 | 40 | 4 | 4 | 0.025000 | 0.705882 | True | fixed detector continuous scores; direct validation calibration | 160 |
| Stage 3: Dense Embeddings | 0.893676638603 | 160 | 40 | 4 | 4 | 0.025000 | 0.686567 | True | fixed detector continuous scores; direct validation calibration | 201 |
| Stage 4: Behavioral Probing | 0.223515199226 | 160 | 40 | 4 | 4 | 0.025000 | 0.274510 | True | fixed detector continuous scores; direct validation calibration | 201 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.956293993204 | 160 | 40 | 4 | 4 | 0.025000 | 0.777778 | True | stratified out-of-fold validation predictions (5 folds; seed 42) | 201 |
| Data Funnel (Strictly Calibrated) | 1.19871794872 | 160 | 40 | 4 | 3 | 0.018750 | 0.837838 | True | direct validation calibration of max(stage1/strict_threshold1, stage2/strict_threshold2) | 151 |
| Data Funnel (Historical OR baseline) | OR baseline | — | — | — | — | — | — | no independent guarantee | historical OR baseline | — |

A selected reject-all threshold is explicitly identified in the JSON report. Threshold selection enumerates each unique finite validation score plus a threshold strictly above the maximum; decisions use score >= threshold. Tie-breaking is highest F1, lowest FPR, then highest threshold.

The configured FPR limit applies to the calibration data only. Held-out test FPR is measured independently and may exceed the validation limit.

The original Data Funnel logical-OR result is retained as a historical baseline, but it has no independent FPR guarantee. A separate continuous funnel score is calibrated under the same hard validation constraint.

## Held-out test results

| Detector | Threshold | Precision | Recall | F1 | Test FPR | ROC-AUC | PR-AUC | FPR exact 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Stage 1: Exact N-gram | 0.5625 | 0.8791 | 0.6667 | 0.7583 | 0.0229 | 0.9512 | 0.8886 | [0.0115, 0.0406] |
| Stage 2: MinHash-LSH | 0.373205741627 | 0.6778 | 0.5083 | 0.5810 | 0.0604 | 0.9621 | 0.8387 | [0.0408, 0.0856] |
| Stage 3: Dense Embeddings | 0.893676638603 | 0.6588 | 0.4667 | 0.5463 | 0.0604 | 0.8839 | 0.6935 | [0.0408, 0.0856] |
| Stage 4: Behavioral Probing | 0.223515199226 | 0.4167 | 0.0833 | 0.1389 | 0.0292 | 0.5844 | 0.2829 | [0.0160, 0.0485] |
| Calibrated Meta-Classifier (Stages 1–4) | 0.956293993204 | 0.7216 | 0.5833 | 0.6452 | 0.0563 | 0.9601 | 0.8361 | [0.0374, 0.0808] |
| Data Funnel (Strictly Calibrated) | 1.19871794872 | 0.7917 | 0.6333 | 0.7037 | 0.0417 | 0.9749 | 0.9072 | [0.0256, 0.0636] |
| Data Funnel (Historical OR baseline) | 1 | 0.7411 | 0.6917 | 0.7155 | 0.0604 | 0.9744 | 0.9044 | [0.0408, 0.0856] |

Bootstrap intervals in the JSON report are stratified item-level 95% intervals conditional on this one run/seed; they are not between-seed uncertainty estimates.

## Per-item model accuracy after corrected filtering

| Test group | N | Base accuracy | LoRA accuracy | Paired LoRA−base change | 95% CI | Exact McNemar p |
|---|---:|---:|---:|---:|---|---:|
| all_test | 600 | 0.5400 | 0.5800 | 0.0400 | [0.0033, 0.0767] | 0.0432551 |
| ground_truth_injected | 120 | 0.5583 | 0.7000 | 0.1417 | [0.0583, 0.2333] | 0.00455138 |
| ground_truth_non_injected | 480 | 0.5354 | 0.5500 | 0.0146 | [-0.0229, 0.0542] | 0.54261 |
| detector_retained | 503 | 0.5706 | 0.5865 | 0.0159 | [-0.0239, 0.0557] | 0.484118 |
| detector_removed | 97 | 0.3814 | 0.5464 | 0.1649 | [0.0619, 0.2784] | 0.00522288 |

- Contaminated items retained after filtering: 50 / 120 (0.4167)
- Contamination prevalence among retained evaluation items: 0.0994
- Clean evaluation items retained: 453 / 480 (0.9437)
- Difference-in-differences estimate (paired LoRA−base change, injected minus clean): 0.1271, 95% CI [0.0271, 0.2250]

The archived experiment contains one evaluation sample at seed 42. The bootstrap quantifies uncertainty across evaluation items only; no multi-seed confidence interval is implied.

## Original versus corrected meta-classifier

| Method | Threshold | Validation FPR | Test F1 | Test FPR |
|---|---:|---:|---:|---:|
| Historical fixed-grid method with unconstrained fallback | 0.95 | 0.0250 | 0.6484 | 0.0583 |
| Strict exhaustive unique-score calibration | 0.956293993204 | 0.0250 | 0.6452 | 0.0563 |

## Original versus corrected detector thresholds

| Detector | Historical threshold | Historical validation FPR | Historical fallback | Corrected threshold | Corrected validation FPR | Corrected test FPR |
|---|---:|---:|---|---:|---:|---:|
| Stage 1: Exact N-gram | 0.55 | 0.0063 | False | 0.5625 | 0.0063 | 0.0229 |
| Stage 2: MinHash-LSH | 0.35 | 0.0250 | False | 0.373205741627 | 0.0250 | 0.0604 |
| Stage 3: Dense Embeddings | 0.9 | 0.0250 | False | 0.893676638603 | 0.0250 | 0.0604 |
| Stage 4: Behavioral Probing | 0.2 | 0.0250 | False | 0.223515199226 | 0.0250 | 0.0292 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.95 | 0.0250 | False | 0.956293993204 | 0.0250 | 0.0563 |
| Data Funnel (Strictly Calibrated) | — | — | — | 1.19871794872 | 0.0187 | 0.0417 |
