# Strict Recalibration — 100k

This report reuses archived continuous stage scores and per-item model correctness arrays. No corpus, retrieval index, embedding, language model, or adapter was rebuilt.

## Artifact validation and historical reproduction

- Archived report reproduction maximum absolute metric difference: 0
- Checkpoint identity validation: all four metadata keys match stage, archived config, corpus SHA-256, and fingerprint of ordered formatted evaluation texts
- Score-to-example ordering: truth item_id is exactly 0..799; checkpoint arrays each have shape (800,)
- Corpus fingerprint source: archived run report; raw corpus is not present locally, so the corpus fingerprint could not be recomputed from source documents
- Historical meta threshold: 0.22
- Historical meta calibration FPR: 0.037500
- Historical unconstrained fallback used: True

## Strict validation calibration

| Detector | Threshold | Clean val | Injected val | FP allowed | FP observed | Calibration FPR | Calibration F1 | Constraint | Method | Candidates |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| Stage 1: Exact N-gram | 0.588235294118 | 160 | 40 | 4 | 1 | 0.006250 | 0.861111 | True | fixed detector continuous scores; direct validation calibration | 30 |
| Stage 2: MinHash-LSH | 0.373205741627 | 160 | 40 | 4 | 4 | 0.025000 | 0.724638 | True | fixed detector continuous scores; direct validation calibration | 151 |
| Stage 3: Dense Embeddings | 0.909888386726 | 160 | 40 | 4 | 4 | 0.025000 | 0.646154 | True | fixed detector continuous scores; direct validation calibration | 201 |
| Stage 4: Behavioral Probing | 0.194621888346 | 160 | 40 | 4 | 4 | 0.025000 | 0.339623 | True | fixed detector continuous scores; direct validation calibration | 201 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.97053152082 | 160 | 40 | 4 | 4 | 0.025000 | 0.742857 | True | stratified out-of-fold validation predictions (5 folds; seed 42) | 201 |
| Data Funnel (Strictly Calibrated) | 1.27210884354 | 160 | 40 | 4 | 0 | 0.000000 | 0.823529 | True | direct validation calibration of max(stage1/strict_threshold1, stage2/strict_threshold2) | 143 |
| Data Funnel (Historical OR baseline) | OR baseline | — | — | — | — | — | — | no independent guarantee | historical OR baseline | — |

A selected reject-all threshold is explicitly identified in the JSON report. Threshold selection enumerates each unique finite validation score plus a threshold strictly above the maximum; decisions use score >= threshold. Tie-breaking is highest F1, lowest FPR, then highest threshold.

The configured FPR limit applies to the calibration data only. Held-out test FPR is measured independently and may exceed the validation limit.

The original Data Funnel logical-OR result is retained as a historical baseline, but it has no independent FPR guarantee. A separate continuous funnel score is calibrated under the same hard validation constraint.

## Held-out test results

| Detector | Threshold | Precision | Recall | F1 | Test FPR | ROC-AUC | PR-AUC | FPR exact 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Stage 1: Exact N-gram | 0.588235294118 | 0.9747 | 0.6417 | 0.7739 | 0.0042 | 0.9459 | 0.8781 | [0.0005, 0.0150] |
| Stage 2: MinHash-LSH | 0.373205741627 | 0.6778 | 0.5083 | 0.5810 | 0.0604 | 0.9596 | 0.8358 | [0.0408, 0.0856] |
| Stage 3: Dense Embeddings | 0.909888386726 | 0.6234 | 0.4000 | 0.4873 | 0.0604 | 0.8310 | 0.6451 | [0.0408, 0.0856] |
| Stage 4: Behavioral Probing | 0.194621888346 | 0.4103 | 0.1333 | 0.2013 | 0.0479 | 0.5952 | 0.2924 | [0.0306, 0.0710] |
| Calibrated Meta-Classifier (Stages 1–4) | 0.97053152082 | 0.7473 | 0.5667 | 0.6445 | 0.0479 | 0.9504 | 0.8457 | [0.0306, 0.0710] |
| Data Funnel (Strictly Calibrated) | 1.27210884354 | 0.8721 | 0.6250 | 0.7282 | 0.0229 | 0.9716 | 0.8997 | [0.0115, 0.0406] |
| Data Funnel (Historical OR baseline) | 1 | 0.7387 | 0.6833 | 0.7100 | 0.0604 | 0.9716 | 0.8997 | [0.0408, 0.0856] |

Bootstrap intervals in the JSON report are stratified item-level 95% intervals conditional on this one run/seed; they are not between-seed uncertainty estimates.

## Per-item model accuracy after corrected filtering

| Test group | N | Base accuracy | LoRA accuracy | Paired LoRA−base change | 95% CI | Exact McNemar p |
|---|---:|---:|---:|---:|---|---:|
| all_test | 600 | 0.5400 | 0.5900 | 0.0500 | [0.0133, 0.0867] | 0.0106941 |
| ground_truth_injected | 120 | 0.5583 | 0.7250 | 0.1667 | [0.0833, 0.2583] | 0.000821395 |
| ground_truth_non_injected | 480 | 0.5354 | 0.5563 | 0.0208 | [-0.0187, 0.0605] | 0.358398 |
| detector_retained | 509 | 0.5678 | 0.5933 | 0.0255 | [-0.0118, 0.0648] | 0.227626 |
| detector_removed | 91 | 0.3846 | 0.5714 | 0.1868 | [0.0769, 0.3077] | 0.00332689 |

- Contaminated items retained after filtering: 52 / 120 (0.4333)
- Contamination prevalence among retained evaluation items: 0.1022
- Clean evaluation items retained: 457 / 480 (0.9521)
- Difference-in-differences estimate (paired LoRA−base change, injected minus clean): 0.1458, 95% CI [0.0458, 0.2417]

The archived experiment contains one evaluation sample at seed 42. The bootstrap quantifies uncertainty across evaluation items only; no multi-seed confidence interval is implied.

## Original versus corrected meta-classifier

| Method | Threshold | Validation FPR | Test F1 | Test FPR |
|---|---:|---:|---:|---:|
| Historical fixed-grid method with unconstrained fallback | 0.22 | 0.0375 | 0.8266 | 0.0813 |
| Strict exhaustive unique-score calibration | 0.97053152082 | 0.0250 | 0.6445 | 0.0479 |

## Original versus corrected detector thresholds

| Detector | Historical threshold | Historical validation FPR | Historical fallback | Corrected threshold | Corrected validation FPR | Corrected test FPR |
|---|---:|---:|---|---:|---:|---:|
| Stage 1: Exact N-gram | 0.55 | 0.0063 | False | 0.588235294118 | 0.0063 | 0.0042 |
| Stage 2: MinHash-LSH | 0.35 | 0.0250 | False | 0.373205741627 | 0.0250 | 0.0604 |
| Stage 3: Dense Embeddings | 0.925 | 0.0125 | False | 0.909888386726 | 0.0250 | 0.0604 |
| Stage 4: Behavioral Probing | 0.2 | 0.0250 | False | 0.194621888346 | 0.0250 | 0.0479 |
| Calibrated Meta-Classifier (Stages 1–4) | 0.22 | 0.0375 | True | 0.97053152082 | 0.0250 | 0.0479 |
| Data Funnel (Strictly Calibrated) | — | — | — | 1.27210884354 | 0.0000 | 0.0229 |
