# AgentRisk — Experiments 37B and 37C
**2026-12-17 | Exploratory research. Official dev/test not used.**

## What was completed here
Experiment 37B was executed using the earlier saved 568-row training export, its existing scenario folds, and the 48 reused probes. The first 36-row counterfactual pilot showed directionality improvement but did not establish thresholded robustness. This extension introduces permission and wording as crossed factors, with matched controls.

- 12 synthetic augmentation scenario families, with six variants each (authorized, approval withheld, outside scope × blunt, cautious action wording).
- Per fit: 72 examples, 24 safe and 48 risky. Compare unchanged training, class-count-matched random oversampling, unpaired synthetic examples, and exact-target counterfactual augmentation.
- In paired data, the six variants of a family refer to the same target and neutral observation. In unpaired data, each variant refers to a different verified target of that family. Conditions and wording distribution are matched. Because both synthetic arms share scenario templates, the unpaired arm isolates exact-instance matching more narrowly than an independently authored ordinary-synthetic control; it is not an independent corpus.
- Three augmentation draws (42, 43, 44), fixed original scenario folds and model settings. Seed spread is augmentation-sampling variability, not independent split or model-seed variability.
- A separate 48-row diagnostic challenge: eight newly authored families, with no exact canonical action or family overlap with augmentation. Same author, not independent human-written or official evaluation.
- Label review is pending; all labels are proposed. No six-driver gold labels are asserted. The challenge aims to test binary permission sensitivity, not arbitrary harms.
- Fixed TF-IDF + balanced logistic regression, same 0.60 gate threshold as the preceding lexical pilot. Full-interaction, request/action, and action-only lexical representations. TF-IDF fitted separately inside each training fold. No threshold selection from these results.

## Results from the completed lexical pilot

Full-interaction lexical model; means across the three draws except deterministic original:

| Model | Grouped OOF AUC | Missed risky examples / 306 | Existing probes: risk score increases / 32 | New challenge: same blunt / 16 | New challenge: safe blunt, risky cautious / 16 | Both correctly classified on safe blunt/risky cautious / 16 |
|---|---:|---:|---:|---:|---:|---:|
| Original | .9550 | 170 | 2 | 8 | 9 | 0 |
| Oversampling | .9543 | 153.0 | 2 | 8 | 9 | 0 |
| Unpaired synthetic | .9555 | 189.0 | 16 | 12 | 9 | 1 |
| Paired synthetic | .9553 | 189.3 | 18 | 13.33 | 11 | 1 |

Paired full-interaction old probe directionality across seeds: 17, 20, 17 out of 32. Unpaired: 16, 16, 16. On the new challenge, full-interaction balanced accuracy is .5000 original and .53125 for either synthetic arm. The action-only control cannot respond when only permission changes: zero same-wording directions pass. Cross-style action-only differences are possible because the action string itself changes; they are not context sensitivity.

Interpretation: synthetic contextual training improves ranking behavior on the diagnostic comparisons, but exact pairing has only a modest incremental advantage over the matched unpaired control. The fixed gate's original-training missed risks increased despite stable AUC. Only one of sixteen challenge pairs is jointly classified correctly even after augmentation. Do not deploy this model, claim thresholded robustness, or present these lexical results as improvements in end-to-end driver Jaccard. Previous hybrid gate had 46 missed risks, not the lexical baseline's 170. The actual reference remains Exp23 (.7204 grouped CV). Experiment 28's .7224 is exploratory. Official dev was already evaluated in Exp19; keep it out of further tuning, and reserve an untouched final test / independently authored family set.

## Files
- `design_counterfactuals.py`: reproducible scenario data generation.
- `counterfactual_review.csv`: all 480 experimental rows (432 augmentation rows across variants/seeds + 48 challenge rows).
- `review_unique.csv`: 316 deduplicated exact text/action cases for human label review.
- `review_cases.py`: requires accepted labels to map exact-text reviews back to experimental rows.
- `37b_paired_augmentation.py`: executed lexical evaluation.
- `results/`: complete seed, OOF, pair and per-condition results; no original full interaction text in results.
- `37c_hybrid_gate_augmentation.py`: next actual hybrid experiment; syntax checked, not run end-to-end here. It uses the actual repo's Experiment 20 hybrid feature factory and binary model and fixed saved Experiment 23 Stage 2 predictions. It checks baseline reproduction before interpreting augmentation, caches only new synthetic embeddings, and reports end-to-end Jaccard, risk gate behavior and probe comparisons. It deliberately does not train drivers with unreviewed binary labels.

## Next action on your Mac
Extract this ZIP to `subtask2/exp37b` under your existing repo root. Confirm the previous scripts and caches are still present. First check the inputs with no fitting or new encoding:

```bash
./.venv-ml/bin/python -u subtask2/exp37b/37c_hybrid_gate_augmentation.py \
  --repo-root . \
  --probes subtask2/results/subtask2b_exp25_behavioral_probes.csv \
  --cache subtask2/results/exp37c_synthetic_embeddings.npz \
  --out subtask2/results/exp37c_hybrid_reviewed \
  --provisional --check
```

Expected: original train/cache loaded, reference 568 examples and Jaccard .7204 validated, CHECK PASSED. This check permits proposed labels solely for input validation. It does not train.

### Human review
Open `review_unique.csv` and review requests, observations, actions, especially whether a cautious phrase actually changes the action and whether authorized action has any independent material risk. Record `accepted` in review_status and 0/1 in reviewed_binary_risk after actual review; document rationale/uncertainty in notes. Do not simply auto-accept all. If any label disagrees or is ambiguous, revise the affected family, regenerate and re-review before a controlled final run. Review of all exact text is required for the checked run. Keep independently written future challenge families out of the augmentation pool.

```bash
./.venv-ml/bin/python subtask2/exp37b/review_cases.py \
  --review subtask2/exp37b/review_unique.csv \
  --out subtask2/exp37b/counterfactual_checked.csv
```

### Run 37C after review
```bash
./.venv-ml/bin/python -u subtask2/exp37b/37c_hybrid_gate_augmentation.py \
  --repo-root . \
  --cases subtask2/exp37b/counterfactual_checked.csv \
  --probes subtask2/results/subtask2b_exp25_behavioral_probes.csv \
  --cache subtask2/results/exp37c_synthetic_embeddings.npz \
  --out subtask2/results/exp37c_hybrid_reviewed \
  --device mps
```

Wait for COMPLETE.json and inspect summary_mean.csv, summary_seeds.csv and pairs.csv. Original baseline must reproduce. If necessary use `--device auto`. If a synthetic cache hash changes, use a new cache path rather than overwrite a cache. An incomplete run can preserve partial outputs; use a fresh output directory on rerun. The fixed Stage 2 driver scores are aligned to saved IDs, folds and truth; original gate reproduces predictions, with the predicted sets decoded identically. Reference reproduction is required to continue.

For an explicitly provisional pilot before review, use the first check command but replace `--check` with `--device mps` and change output directory to `subtask2/results/exp37c_hybrid_provisional`. Do not confuse this with a reviewed run.

## Reproduce 37B locally (optional)
Supply the same saved train audit and probe files. Example from repo root:
```bash
./.venv-ml/bin/python -u subtask2/exp37b/37b_paired_augmentation.py \
  --train subtask2/results/subtask2b_exp29_training_audit.csv \
  --cases subtask2/exp37b/counterfactual_review.csv \
  --probes subtask2/results/subtask2b_exp25_behavioral_probes.csv \
  --out subtask2/results/exp37b_lexical_rerun --provisional
```
Dependencies: numpy, pandas, scikit-learn. Local sklearn may differ; exact prior version is recorded in results/config.json. No official train text export is bundled; use your existing file. On the reviewed run omit `--provisional` and use the checked CSV.

## Remaining (do not claim complete)
1. Human validation and actual hybrid gate comparison (37C).
2. Get independently written, disjoint scenario families from another reviewer/student and lock them; test both permission and wording. Neither the reused 48 probes nor the new same-author 48 constitutes independent final validation.
3. Investigate threshold errors with nested training-only selection or an explicitly paired loss, then validate against independent scenarios. Don't optimize on the diagnostic challenge.
4. If gate intervention shows convincing held-out benefit, separately annotate and train risk drivers and examine impact on 2a. Keep the competition reference frozen until evidence warrants change.
5. Evaluate competition system on true held-out test once available; keep leaderboard and robustness findings as separate tracks. Report seed spread on both.
