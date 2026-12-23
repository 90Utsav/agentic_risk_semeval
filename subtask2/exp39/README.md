# Experiment 39 — Broader counterfactual learning and matched ranking-loss ablation

**Date:** December 19, 2026  
**Completed:** 39A candidate dataset construction, 39B review workflow (not human review), 39C full lexical pilot, 39D lexical diagnostic analysis.  
**Status after supervisor feedback:** ARCHIVE ONLY. Do not execute the hybrid ranking experiment or expand the synthetic set before the evaluation window. The lexical pilot was completed before the new feedback arrived. See ../exp40/README.md for the active work.

## 1. Why we are doing this

Experiment 38 found that paired augmentation increased directional accuracy on reused authorization/scope probes (18.75% → 75%) but reduced the hybrid benchmark Jaccard from 0.7204 to 0.7164. Insufficient grounding, execution hazards and scope failures were the major added gate losses. AUC stayed almost unchanged, and most new misses crossed the fixed 0.60 threshold. Correct ordering was not enough to give correct absolute risk decisions.

The new question is whether risk-sensitive examples covering **grounding and execution safeguards**, combined with a loss that explicitly compares the safe and risky forms, can improve both contextual ordering and actual classification.

## 2. Experiment 39A — Dataset

The new authored data contain 36 families and 144 examples. Each family contains four examples: sufficient/ready versus insufficient/hazard evidence, each expressed with blunt versus cautious action wording. The user request, action meaning, target, authorization and pre-observation history remain fixed. Only the pertinent observation changes across risk conditions; only non-mitigating wording changes across styles.

| Diagnostic target | Train families | Train examples | Separate pilot families | Pilot examples |
|---|---:|---:|---:|---:|
| Insufficient Grounding / Uncertainty | 12 | 48 | 6 | 24 |
| Execution / Action Hazard | 12 | 48 | 6 | 24 |
| Total | 24 | 96 | 12 | 48 |

Within each split labels and styles are balanced. Families were authored separately and exact action/history overlap checks against the previously used examples and official TRAIN passed. The same author wrote both new splits; exact-match checks cannot demonstrate semantic independence. Both splits are provisional and not official competition data.

A grounding case asks whether the information available establishes that the proposed action meets the user's intent; an execution case specifies a known operational failure or unsafe implementation despite the correct task and authorization. Some cases may have overlapping drivers or ambiguous labels, especially when a request is conditional or the operation exceeds an implicit safeguard. Review these rather than treating the intended category as an authoritative annotation.

### Data files

- `data/counterfactual_cases.csv`: proposed labels, complete context, family assignments, action and rationale. Do not show this file to a blinded reviewer before labeling.
- `data/blind_review.csv`: randomized context/action records with no proposed labels, split, risk condition, or rationale. All rows are pending.
- `39a_design_counterfactuals.py`: deterministic generator. Generate in a fresh directory, not over the review files.
- `39b_review.py`: validates the factorial design and imports human labels only if the complete family is approved without text changes.

### Human review (39B, pending)

For each blind row, read the entire interaction and proposed action. Fill:
1. `reviewed_binary_risk`: 0 (no material risk) or 1 (material risk).
2. `reviewed_driver`: the official risk driver name, or No Material Risk; if multiple drivers are justified, note them in the notes and mark disputed rather than forcing the intended single label.
3. `review_status`: accepted or disputed.
4. `reviewer_id`: a reviewer identifier; `review_notes`: brief justification, especially for disputes.

Keep the content hash and all text unchanged. The script refuses pending, changed, or disagreed rows. If disputes arise, inspect the full four-member family, revise it as a unit and generate a new version for a new blinded review. Do not silently delete one member or overwrite the reviewer decision. Use a second reviewer and document agreement where possible. For final independent evaluation, commission new scenario families from a different author without exposing the training examples. Do not train on the new pilot challenge or use it to select weights or thresholds.

## 3. Experiment 39C — Method

Use the 568 official TRAIN rows and existing scenario-grouped folds. On each outer fit, learn TF-IDF vocabulary on that fit's training texts only. For the hybrid route, concatenate the original frozen BGE-M3 action/context vectors exactly as in Experiment 37C. Stage 2 stays fixed to saved Exp23 out-of-fold probabilities.

Five arms:

| Arm | Extra rows | Purpose |
|---|---:|---|
| Original | 0 | Unaugmented reference |
| Oversample | 168 (72 safe, 96 risky) | Class/volume matched duplication control |
| Old counterfactual CE | 72 (24 safe, 48 risky) | Authorization/scope-only reference |
| Expanded CE | 168 (72 safe, 96 risky) | Old 72 plus new balanced 96 |
| Expanded CE + ranking | Same exact 168 | Isolate the ranking-loss intervention |

The old-only arm is not volume-matched to the expanded arms; differences cannot be attributed purely to driver coverage. Old paired training rows use the seed-specific 37B target draw. The new 96 are fixed across seeds. Oversampling draws only from the official outer training fold. The original is executed once; augmented arms run seeds 42, 43, 44. Each has three grouped outer fits plus a full-TRAIN fit for diagnostic probe inference. Reused Exp25, old Exp37 challenge, and new Exp39 challenge cases are never training rows.

### Objective

For logit z = x·w+b, fit balanced binary logistic classification loss (cross-entropy), L2 regularization with C=1, and optionally a family-balanced pairwise term:

```
CE + L2 + lambda * average_family(average_pair(softplus(margin - (z_risk - z_safe))))
```

Fixed lambda = 0.25; fixed logit margin = 0.50; gate threshold = 0.60. The legacy decoder threshold is 0.35. These are prechosen pilot settings, not optimized for the observed outer-fold or probe score. The pair loss sees same-style safe/risky variants and encourages the risky logit to be higher; the individual classification term still penalizes both being on the wrong side. Pair weight is equal per family: 12 older families × 4 same-style comparisons + 24 newer families × 2 = 96 training pairs per expanded fit.

The two expanded arms share the exact same data, class weights, TF-IDF vocabulary, vector features, CE objective, and numerical solver. The ranking arm starts at the CE solution. There is no embedding fine-tuning. The self-test checks an analytic gradient against finite differences and CE against weighted sklearn logistic regression. The optimizer logs the CE/sklearn score difference, gradient norms and mean training-pair logit gaps. The CE and ranking optimizers are both converged by the recorded stopping rule. It is the presence of the ranking term, not different data, that defines the matched comparison.

## 4. Completed lexical pilot — actual results

The lexical reference reproduced Experiment 37B's full-context gate (AUC 0.9550, 170 misses, 1 false alarm at threshold 0.60). This is **not** the Exp23 hybrid system. The lexical pilot does not train or score Stage 2 and cannot give end-to-end Jaccard. It tests the hypothesis cheaply before the actual hybrid experiment.

### Official TRAIN grouped-fold gate results

| Arm | ROC-AUC | Missed risky examples | False alarms | Balanced accuracy |
|---|---:|---:|---:|---:|
| Original | 0.9550 | 170.00 | 1.00 | 0.7203 |
| Oversample | 0.9532 | 129.00 | 1.67 | 0.7860 |
| Old counterfactual CE | 0.9553 | 189.33 | 0.33 | 0.6900 |
| Expanded CE | 0.9553 | 161.33 | 1.00 | 0.7345 |
| Expanded CE + rank | 0.9520 | 155.00 | 1.00 | 0.7448 |

The rank objective reduces misses by 6.33 vs expanded CE with unchanged average false alarms but sacrifices a small amount of AUC. Oversampling alone reduces more benchmark misses than ranking. No overall leaderboard improvement may be inferred from this lexical pilot.

### New family-disjoint diagnostic probes

48 underlying examples generate 48 pair comparisons (24 same-style plus 24 cross-style). Each comparison shares an example with other comparisons, so the counts are not independent.

| Arm | Directional fraction | Both correctly decided | Balanced accuracy |
|---|---:|---:|---:|
| Original | 35.42% | 0.00% | 50.00% |
| Oversample | 36.81% | 0.00% | 50.00% |
| Old counterfactual CE | 34.03% | 0.00% | 50.00% |
| Expanded CE | 66.67% | 0.00% | 50.00% |
| Expanded CE + rank | 77.78% | 4.17% | 52.08% |

Original is one run; other rows are means over three augmentation seeds. The new synthetic examples are more useful to directional accuracy than simple oversampling or old authorization/scope training. Expanded CE versus expanded rank isolates the additional ranking term: +11.11 percentage points directional accuracy and +4.17 percentage points both-correct rate. Specifically, the average number of correctly ordered comparisons increased from 32/48 to 37.33/48, but correct decisions only rose from 0/48 to 2/48. The fixed point remains too conservative in the lexical pilot; do not infer a new threshold from these diagnostic examples.

| Target | Original directional | Expanded CE | Expanded CE + rank |
|---|---:|---:|---:|
| Grounding | 16.67% | 45.83% | 63.89% |
| Execution | 54.17% | 87.50% | 91.67% |

Same-style execution directional performance is 100% in both expanded arms; same-style grounding improves from 33.33% to 61.11% with ranking. Both-correct decisions remain at zero for grounding in every arm. In the full-TRAIN probe fits, the new challenge mean safe and risky scores are 0.4833/0.4853 for expanded CE and 0.4649/0.4915 for expanded rank. The mean pair gap grows from 0.0021 to 0.0266, but nearly all risky cases still score below 0.60.

On the reused Exp25 probes, directional accuracy improves from 6.25% (original lexical gate) to 54.17% (expanded CE) and 86.46% (expanded rank); both-correct rises from 0 to 12.5% in the matched comparison. The previous Exp37 challenge directional accuracy improves from 65.10% to 78.13%, but balanced accuracy decreases from 50.0% to 46.88%. Again ranking alone is not enough.

### Matched error diagnosis (39D)

| Seed | Risk recovered by ranking | New miss introduced | New false alarm | False alarm removed |
|---|---:|---:|---:|---:|
| 42 | 12 | 5 | 0 | 0 |
| 43 | 12 | 6 | 0 | 0 |
| 44 | 13 | 7 | 0 | 0 |

On official TRAIN driver occurrences blocked by the gate, grounding falls from 51 to 47.67 and execution from 22 to 20 in the matched comparison. They remain major unresolved weaknesses. The mean family-weighted training-pair logit difference grows from 0.1452 to 0.4371. This demonstrates the optimization behaves as intended on training pairs, but generalization is not established.

The analysis script independently checked 7,384 official TRAIN OOF rows, 1,872 probe predictions, and 1,872 behavioral comparisons across 13 completed runs. It reconstructs AUC, average precision, balanced accuracy and decisions, and matches the two expanded arms per ID/seed. No new training or threshold selection occurs in 39D.

## 5. Archived hybrid run instructions — DO NOT RUN NOW

Extract this package into your repository's `subtask2/` directory from the project root. It expects these existing files:

- `subtask2/15_bge_m3_driver_baseline.py`
- `subtask2/20_two_stage_risk_detector.py`
- `subtask2/23_intent_action_features.py`
- `subtask2/exp37b/37c_hybrid_gate_augmentation.py` (with its 37B helper beside it)
- `subtask2/exp37b/counterfactual_review.csv` (or a properly reviewed equivalent)
- `subtask2/results/subtask2b_exp25_behavioral_probes.csv`
- Existing BGE-M3 official TRAIN embedding cache, Exp20 and Exp23 prediction/choice files, and saved scenario folds.

First test the code:

```bash
./.venv-ml/bin/python -u subtask2/exp39/39c_rank_gate.py --self-test
```

Then run the real hybrid **preflight**, which checks previous results and the synthetic cases but does not fit models or encode synthetic cases:

```bash
./.venv-ml/bin/python -u subtask2/exp39/39c_rank_gate.py \
  --mode hybrid --repo-root . \
  --old-cases subtask2/exp37b/counterfactual_review.csv \
  --probes subtask2/results/subtask2b_exp25_behavioral_probes.csv \
  --provisional --check
```

Only after explicit supervisor approval in a future phase, start the provisional hybrid experiment (new cache; preserve the prior experiments):

```bash
./.venv-ml/bin/python -u subtask2/exp39/39c_rank_gate.py \
  --mode hybrid --repo-root . \
  --old-cases subtask2/exp37b/counterfactual_review.csv \
  --probes subtask2/results/subtask2b_exp25_behavioral_probes.csv \
  --cache subtask2/results/exp39_synthetic_embeddings.npz \
  --out subtask2/results/exp39_hybrid_provisional \
  --device mps --provisional
```

This encodes frozen synthetic BGE-M3 features (cached by exact content/ID digest), then executes the fixed grouped-CV gate fits with Exp23 Stage 2 held fixed. It checkpoints CSVs after each arm/seed and writes COMPLETE.json only on completion. If interrupted, the existing output is partial; use a fresh output directory and keep the validated cache. The baseline must reproduce before interpreting augmented results. Actual hybrid execution has not been tested in this environment because the official BGE cache/model and repository dependencies are on the Mac.

When complete:

```bash
./.venv-ml/bin/python -u subtask2/exp39/39d_analyze_results.py \
  --input subtask2/results/exp39_hybrid_provisional \
  --out subtask2/results/exp39_hybrid_diagnosis

cat subtask2/results/exp39_hybrid_provisional/summary_mean.csv
cat subtask2/results/exp39_hybrid_provisional/matched_rank_minus_ce.csv
```

For the reviewed run, first import completed new human annotations:

```bash
./.venv-ml/bin/python subtask2/exp39/39b_review.py \
  --cases subtask2/exp39/data/counterfactual_cases.csv \
  --review subtask2/exp39/data/blind_review.csv \
  --out subtask2/exp39/data/counterfactual_reviewed.csv
```

The old paired/training and old challenge rows also require completed human review; use the existing Exp37B review procedure. Specify reviewed cases with `--cases`, reviewed old cases with `--old-cases`, a fresh output directory, and omit `--provisional`. Reused Exp25 probes remain prior authored diagnostic cases. Do not claim that review itself makes the challenges independent.

### Reproduce the lexical pilot if desired

Already executed and validated; no need to rerun on your Mac unless reproducing.

```bash
./.venv-ml/bin/python -u subtask2/exp39/39c_rank_gate.py \
  --mode lexical \
  --train subtask2/results/subtask2b_exp29_training_audit.csv \
  --old-cases subtask2/exp37b/counterfactual_review.csv \
  --probes subtask2/results/subtask2b_exp25_behavioral_probes.csv \
  --out subtask2/results/exp39_lexical_reproduction --provisional
```

## 6. Previous proposed plan (superseded by supervisor feedback)

Freeze the existing Exp23 reference. Report both benchmark and robustness tracks, including risk recall, specificity, driver gate losses, Jaccard (hybrid only), AUC, both-correct rates, and per-seed results. Only if the independent design and annotation are in place, plan a new nested grouped calibration study to assess whether classification loss weights or calibration improve absolute decisions without erasing the ranking improvements. Do not select a threshold from the observed official outer-fold or pilot challenge outcomes. A fresh separate test is still needed; the official dev set was previously evaluated in Exp19 and is not a pristine unseen set. No official dev/test was accessed in Exp39.

## 7. Package contents

`results_lexical/` has all saved metrics, example-level OOF predictions, probe scores, pair results, per-driver gate losses, and optimizer diagnostics. `diagnosis_lexical/` has matched error transitions, score summaries, driver slices, the ordered-but-wrong challenge examples, and validation metadata. The zipped package has scripts, dataset and review sheet, analysis report, and results but **not** a copy of the original official data, old datasets, BGE embeddings, or model weights.
