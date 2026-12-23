# December 19, 2026 — priority work after supervisor feedback

**Run Exp23 freeze first.** The original Exp23 remains the leaderboard candidate:
TRAIN grouped-CV Jaccard 0.7204, AUC 0.9593, 46 missed risks, 18 false alarms.
The official dev split was already examined in Exp19; the new frozen check is not a pristine independent test.
Do not train on dev or use its labels for tuning. The official scorer/submission is still to be confirmed.

## 1 — Freeze the leaderboard baseline

Download the package and extract **from your repository root**:
```bash
unzip "subtask2/AgentRisk_Dec19_Priority_Work.zip" -d subtask2
```
If the ZIP is in Downloads, substitute "$HOME/Downloads/AgentRisk_Dec19_Priority_Work.zip".
Do not overwrite your existing experiment folders. Existing scripts 15/20/23, Exp37B/C helper and cases, and their caches must remain available.

```bash
./.venv-ml/bin/python -u subtask2/exp40/40c_freeze_exp23.py \
  --repo-root . --bundle subtask2/results/exp23_frozen_leaderboard --check
```

Once the check succeeds, run the same command with **--freeze** instead of --check.
This fits only all 568 TRAIN examples, serializes TF-IDF, the binary gate and 6 driver classifiers, and records source hashes, model checksum, fixed thresholds and environment. Neither stage uses augmentation. For Stage 2 only, append request and request/action relationship blocks. Thresholds .60/.35; no retuning.

After verifying the freeze and, ideally, confirming the evaluation window with the supervisor, run the same command with **--dev --device mps** instead of --freeze. It reads only DEV inputs for frozen inference, saves predictions, then scores from the labels. A marker prevents successful reevaluation. Do not delete the marker to tune. Send manifest.json and dev_evaluation.json, not the model pickle. Predictions are internal diagnostic format, **not official submission format**. Do not upload before verifying competition rules and scorer.

Local testing: syntax check and synthetic integrity self-test passed. Full integration requires your Mac repository and BGE caches, so it has not yet been run.

## 2 — Nested threshold selection on the previous 37C experiment

No new synthetic cases. Use the original provisional 37C inputs/cache; start with the existing original folds:
```bash
./.venv-ml/bin/python -u subtask2/exp40/40b_nested_gate_calibration.py \
  --repo-root . \
  --cases subtask2/exp37b/counterfactual_review.csv \
  --probes subtask2/results/subtask2b_exp25_behavioral_probes.csv \
  --cache subtask2/results/exp37c_synthetic_embeddings.npz \
  --prior-oof subtask2/results/exp37c_hybrid_provisional/oof.csv \
  --out subtask2/results/exp40b_nested_gate \
  --device mps --provisional --check
```
Run again removing **--check** only after success. The full run uses 3 group-held-out inner folds inside each outer TRAIN split for each of 10 arm/seed combinations. Both the TF-IDF vocabulary and classifier are fitted within each inner training partition. The original Exp23 driver decoder is fixed at .35, Stage 2 re-fitted for inner selection without synthetic examples. Gate threshold grid .30–.80 by .025; choose mean inner Jaccard, with closest-to-.60 then higher cutoff tie break. Outer predictions are scored once with fixed .60 and nested-selected cutoff. No dev/test labels. Existing outer fold Stage 2 reference is preserved; all fixed gate decisions must reproduce the saved 37C outputs.

After completion, return summary_mean.csv, summary_seed_sd.csv, threshold_choices.csv, probe_pair_summary.csv, and COMPLETE.json. If time permits, repeat the entire run with a new output directory and --repeat-fold-seeds 42 43 44 (additional grouped assignments by severity); considerably more fitting. Do not use the resulting outer scores to pick individual thresholds. Report per-seed/assignment results, including scenario-cluster CIs, not averaged CI endpoints.
The selection self-test passed; full hybrid execution has not been run here.

## 3 — Completed Exp40A synthetic-origin audit

568 official TRAIN rows, 156 deduplicated old paired synthetic inputs, 96 new provisional training inputs (no challenge rows). Three stratified group folds, split seeds 42/43/44. Balanced logistic C=1 on training-only standardized log lengths (context/action words and characters, step count), or train-only 20,000 unigram/bigram TF-IDF on context/action/both; threshold .5. No risk-label model is trained.
Across all three seeds, length-only origin classifier AUC and balanced accuracy were 1.000 for old, new, and combined data. Official context median 450.5 words (range 136–1325), old paired median 68 (62–76), new median 67 (57–76). Even action-only AUC is 0.9939 (combined), though its threshold classification is imperfect. Synthetic interactions are far shorter than real interactions. This is evidence of a distribution shortcut opportunity, not proof the risk model uses it. Stop expansion until realistic lengths and turns, author independence and blind annotation are in place. CSVs, seed results, config and OOF scores are in synthetic_real_results/.

## 4 — Archived Exp39

The lexical-only pilot completed before the revised priorities arrived. 144 newly authored candidate examples, 96 train/48 same-author challenge, still unreviewed; 13 runs. Challenge directional accuracy 35.42% baseline, 66.67% expanded CE, 77.78% ranking; both-correct 0%, 0%, 4.17%. Thus ranking did not solve classification. No end-to-end Jaccard, no official dev. **Do not run the hybrid ranking pilot now.** Content and raw results preserved in exp39/; read its README for detailed design and limits.

## Remaining work (not completed)

- Official scorer/practice submission and confirm train+dev competition rules; baseline for 2a using same original features.
- Standalone Safeguard full binary + six-driver policy across 568 + 48 existing probes; then use its outputs and existing OOF gate score in a small fold-local stacker. Freeze policy first; no dev tuning.
- Independent scenario families, different author, full review with disagreements logged before scoring. Expand to realistic length and roles; both-members-correct is the primary robustness metric. No modifications to already-scored labels.
- Ranking-loss work parked until the evaluation window, per supervisor.
