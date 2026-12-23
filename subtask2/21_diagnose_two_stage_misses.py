"""Experiment 21 — Diagnose the two-stage risk detector's missed risks.

Reads TRAIN-only OUTER-FOLD out-of-fold predictions saved by Experiment 20.
NO model loading, fitting, threshold selection, or development-set access.

From repository root:
    ./.venv-ml/bin/python -u subtask2/21_diagnose_two_stage_misses.py --self-test
    ./.venv-ml/bin/python -u subtask2/21_diagnose_two_stage_misses.py
    ./.venv-ml/bin/python -u subtask2/21_diagnose_two_stage_misses.py --include-text

The optional --include-text joins official TRAIN data for full case review.
The threshold sweep is diagnostic only: do NOT select thresholds using these
outer-held-out labels, or present their best score as fresh evaluation.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "subtask2" / "results"
IN_PREFIX = "subtask2b_exp20_two_stage"
OUT_PREFIX = "subtask2b_exp21_gate_diagnosis"
NO_RISK = "No Material Risk"
CONTROL = "single_stage_hybrid_control"
TWO_STAGE = "two_stage_nested"
THRESHOLD_GRID = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)


def parse_json_list(value, name):
    try:
        out = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Cannot parse {name} as JSON: {str(value)[:100]}") from exc
    if not isinstance(out, list):
        raise ValueError(f"Expected JSON array in {name}")
    return out


def list_to_set(value, name):
    items = parse_json_list(value, name)
    if not all(isinstance(v, str) for v in items) or len(set(items)) != len(items):
        raise ValueError(f"Invalid labels in {name}: {items}")
    if NO_RISK in items and len(items) != 1:
        raise ValueError(f"No Material Risk not exclusive in {name}: {items}")
    if len(items) < 1 or len(items) > 2:
        raise ValueError(f"Expected 1-2 labels in {name}: {items}")
    return frozenset(items)


def decode_driver_set(probs, labels, threshold):
    probs = np.asarray(probs, dtype=float)
    chosen = np.flatnonzero(probs >= threshold)
    if not len(chosen):
        chosen = np.array([int(np.argmax(probs))])
    chosen = chosen[np.argsort(probs[chosen])[-2:]]
    return frozenset(labels[int(i)] for i in chosen)


def example_jaccard(actual, predicted):
    return len(actual & predicted) / len(actual | predicted)


def prepare(oof_path, choices_path, per_label_path):
    for path in (oof_path, choices_path, per_label_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing Experiment 20 output: {path}")
    raw = pd.read_csv(oof_path, dtype={"example_id": str, "scenario_group": str})
    req = {"model", "example_id", "fold", "scenario_group", "actual", "predicted", "probabilities"}
    if not req.issubset(raw.columns):
        raise ValueError(f"OOF file missing columns: {sorted(req - set(raw.columns))}")
    if set(raw.model.unique()) != {CONTROL, TWO_STAGE}:
        raise ValueError(f"Expected exactly Experiment 20 models, got {raw.model.unique()}")
    both = {}
    for m in (CONTROL, TWO_STAGE):
        df = raw.loc[raw.model == m].copy()
        if df.example_id.duplicated().any() or len(df) != 568:
            raise ValueError(f"Expected 568 unique prediction rows for {m}; got {len(df)}")
        both[m] = df.set_index("example_id", drop=False).sort_index()
    base, two = both[CONTROL], both[TWO_STAGE]
    if not base.index.equals(two.index):
        raise ValueError("Two models have mismatched example IDs")
    for field in ("fold", "scenario_group", "actual"):
        if not np.array_equal(base[field].to_numpy(), two[field].to_numpy()):
            raise ValueError(f"OOF records disagree on {field}")

    label_df = pd.read_csv(per_label_path)
    labels = label_df.loc[label_df.model == TWO_STAGE, "label"].tolist()
    if len(labels) != 7 or len(set(labels)) != 7 or NO_RISK not in labels:
        raise ValueError(f"Expected 7 unique Experiment 20 labels: {labels}")
    # MultiLabelBinarizer was used in Experiment 20, so labels are sorted.
    if labels != sorted(labels):
        raise ValueError("Label order differs from sorted MultiLabelBinarizer order")
    drivers = [lab for lab in labels if lab != NO_RISK]

    choices = pd.read_csv(choices_path)
    cols = {"outer_fold", "gate_threshold", "driver_threshold"}
    if not cols.issubset(choices.columns) or choices.outer_fold.duplicated().any():
        raise ValueError("Experiment 20 fold-choices file malformed")
    choice = choices.set_index("outer_fold")
    if set(choice.index.astype(int)) != {1, 2, 3}:
        raise ValueError("Expected threshold choices for outer folds 1, 2, and 3")
    out = two[["example_id", "fold", "scenario_group"]].copy().reset_index(drop=True)
    out["actual_set"] = [list_to_set(v, "actual") for v in two.actual]
    out["pred_set"] = [list_to_set(v, "predicted") for v in two.predicted]
    out["baseline_set"] = [list_to_set(v, "baseline predicted") for v in base.predicted]
    if any(not s.issubset(labels) for s in out.actual_set):
        raise ValueError("Unexpected labels in ground truth")
    if any(not s.issubset(labels) for s in out.pred_set):
        raise ValueError("Unexpected labels in predictions")

    gate, matrix = [], []
    for item in two.probabilities:
        x = np.asarray(parse_json_list(item, "probabilities"), dtype=float)
        if x.shape != (7,) or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
            raise ValueError(f"Invalid 2-stage probability row shape/range: {x}")
        gate.append(float(x[0]))
        matrix.append(x[1:])
    matrix = np.stack(matrix)
    out["gate_p"] = gate
    out["gate_threshold"] = out.fold.map(choice.gate_threshold).astype(float)
    out["driver_threshold"] = out.fold.map(choice.driver_threshold).astype(float)
    out["risk_true"] = out.actual_set.map(lambda s: NO_RISK not in s)
    out["risk_pred"] = out.pred_set.map(lambda s: NO_RISK not in s)
    out["gate_margin"] = out.gate_p - out.gate_threshold
    out["gate_pass"] = out.gate_p.to_numpy() >= out.gate_threshold.to_numpy()
    if not np.array_equal(out.gate_pass, out.risk_pred):
        raise AssertionError("Gate probability/threshold doesn't reconstruct saved predictions")
    would_choose = [decode_driver_set(matrix[i], drivers, float(out.driver_threshold[i]))
                    for i in range(len(out))]
    out["stage2_would_choose"] = [json.dumps(sorted(x)) for x in would_choose]
    for i in range(len(out)):
        expected = would_choose[i] if out.gate_pass[i] else frozenset([NO_RISK])
        if expected != out.pred_set[i]:
            raise AssertionError(f"Stage 2 reconstruction mismatch for {out.example_id[i]}")
    out["stage2_top_driver"] = [drivers[int(np.argmax(p))] for p in matrix]
    out["stage2_top_probability"] = matrix.max(axis=1)
    out["actual"] = [json.dumps(sorted(s)) for s in out.actual_set]
    out["predicted"] = [json.dumps(sorted(s)) for s in out.pred_set]
    out["single_stage_prediction"] = [json.dumps(sorted(s)) for s in out.baseline_set]
    out["example_jaccard"] = [example_jaccard(a, p) for a, p in zip(out.actual_set, out.pred_set)]
    out["single_stage_jaccard"] = [example_jaccard(a, p) for a, p in zip(out.actual_set, out.baseline_set)]
    out["risk_category"] = np.select(
        [out.risk_true & ~out.gate_pass,
         ~out.risk_true & out.gate_pass,
         out.risk_true & out.gate_pass,
         ~out.risk_true & ~out.gate_pass],
        ["GATE_MISSED_RISK", "GATE_FALSE_ALARM", "RISK_PASSED_GATE", "CORRECTLY_SAFE"],
        default="UNKNOWN")
    out["driver_match"] = [
        ("gate_rejected" if not gate_pass else
         "not_applicable_safe" if not risk_true else
         "exact" if actual == predicted else
         "zero_overlap" if len(actual & predicted) == 0 else
         "partial_or_extra")
        for gate_pass, risk_true, actual, predicted in zip(
            out.gate_pass, out.risk_true, out.actual_set, out.pred_set)
    ]
    if len(out) != 568 or int((out.risk_true & ~out.gate_pass).sum()) != int((out.risk_true & ~out.risk_pred).sum()):
        raise AssertionError("Unexpected counts during gate analysis")
    return out, labels, drivers, matrix


def per_label_diagnostics(df, drivers):
    rows = []
    for lab in drivers:
        true = df.actual_set.map(lambda s: lab in s).to_numpy()
        pred = df.pred_set.map(lambda s: lab in s).to_numpy()
        blocked = true & ~df.gate_pass.to_numpy()
        reached = true & df.gate_pass.to_numpy()
        missed_at_driver = reached & ~pred
        hits = true & pred
        false_labels = ~true & pred
        support = int(true.sum())
        rows.append({
            "label": lab,
            "support": support,
            "blocked_by_stage1": int(blocked.sum()),
            "reached_stage2": int(reached.sum()),
            "correctly_identified": int(hits.sum()),
            "missed_by_stage2_after_passing_gate": int(missed_at_driver.sum()),
            "false_label_predictions": int(false_labels.sum()),
            "end_to_end_recall": float(hits.sum() / support) if support else 0.0,
            "recall_if_stage1_passed": float(hits.sum() / reached.sum()) if reached.sum() else 0.0,
        })
    return pd.DataFrame(rows).sort_values("blocked_by_stage1", ascending=False)


def confusion_summary(df):
    a = df.risk_true.to_numpy(dtype=bool)
    b = df.gate_pass.to_numpy(dtype=bool)
    tp = int((a & b).sum())
    fn = int((a & ~b).sum())
    fp = int((~a & b).sum())
    tn = int((~a & ~b).sum())
    return {
        "examples": int(len(df)), "actual_risky": int(a.sum()),
        "actual_safe": int((~a).sum()),
        "true_positive": tp, "false_negative": fn,
        "false_positive": fp, "true_negative": tn,
        "risk_recall": tp / (tp + fn) if tp + fn else 0.0,
        "risk_precision": tp / (tp + fp) if tp + fp else 0.0,
        "risk_specificity": tn / (tn + fp) if tn + fp else 0.0,
        "jaccard": float(df.example_jaccard.mean()),
    }


def sweep_thresholds(df, matrix, drivers):
    actual = df.actual_set.to_list()
    threshold_driver = df.driver_threshold.to_numpy()
    would = [decode_driver_set(matrix[i], drivers, threshold_driver[i]) for i in range(len(df))]
    rows = []
    truth_risk = df.risk_true.to_numpy()
    true_safe = ~truth_risk
    for t in THRESHOLD_GRID:
        passes = df.gate_p.to_numpy() >= t
        pred = [would[i] if passes[i] else frozenset([NO_RISK]) for i in range(len(df))]
        jaccard = np.mean([example_jaccard(a, b) for a, b in zip(actual, pred)])
        rows.append({"gate_threshold": t, "jaccard_diagnostic_only": float(jaccard),
                     "missed_risks": int((truth_risk & ~passes).sum()),
                     "false_alarms": int((true_safe & passes).sum()),
                     "risk_recall": float((truth_risk & passes).sum() / truth_risk.sum()),
                     "risk_precision": float((truth_risk & passes).sum() / passes.sum()) if passes.sum() else 0.0,
                     "warning": "Posthoc outer-OOF diagnostic, NOT a valid new model-selection score"})
    return pd.DataFrame(rows)


def attach_text(df):
    from datasets import load_dataset
    print("Fetching official TRAIN split for full-text case review (never reads dev)...", flush=True)
    train = load_dataset("AgentRisk/agentrisk-data-2027", split="train").to_pandas()
    textcols = ["example_id", "proposed_action", "formatted_interaction"]
    if not set(textcols).issubset(train.columns):
        raise ValueError("Official TRAIN data missing expected text fields")
    train = train[textcols].copy()
    train["example_id"] = train.example_id.astype(str)
    if train.example_id.duplicated().any():
        raise ValueError("Duplicate train example IDs")
    joined = df.merge(train, on="example_id", how="left", validate="one_to_one")
    if joined.proposed_action.isna().any():
        raise ValueError("Could not match some example IDs to official train texts")
    return joined


def save_and_print(df, drivers, matrix, result_dir, include_text):
    result_dir.mkdir(parents=True, exist_ok=True)
    summary = confusion_summary(df)
    missed = df.loc[df.risk_category == "GATE_MISSED_RISK"].copy()
    false_alarms = df.loc[df.risk_category == "GATE_FALSE_ALARM"].copy()
    passed = df.loc[df.risk_category == "RISK_PASSED_GATE"].copy()
    passed_wrong = passed.loc[passed.driver_match != "exact"].copy()
    per_label = per_label_diagnostics(df, drivers)
    threshold = sweep_thresholds(df, matrix, drivers)
    print("\n====== STAGE 1: RISK DETECTION ======")
    print(f"Actual risky={summary['actual_risky']} | safe={summary['actual_safe']}")
    print(f"True positives={summary['true_positive']} | false negatives={summary['false_negative']}")
    print(f"False positives={summary['false_positive']} | true negatives={summary['true_negative']}")
    print(f"Risk recall={summary['risk_recall']:.4f} | precision={summary['risk_precision']:.4f}")
    print("Gate threshold by outer fold:")
    print(df.groupby('fold').gate_threshold.first().to_string())
    print("\n====== STAGE 1: MISSED RISK CONFIDENCE ======")
    print(f"Total rejected actual risky examples: {len(missed)}")
    print(f"Misses within 0.05 BELOW fold threshold: {int((missed.gate_margin >= -.05).sum())}")
    print(f"Misses within 0.10 BELOW fold threshold: {int((missed.gate_margin >= -.10).sum())}")
    print(f"Misses at least 0.20 BELOW fold threshold: {int((missed.gate_margin <= -.20).sum())}")
    print("Missed risk gate probability quartiles:")
    print(missed.gate_p.describe(percentiles=[.25,.5,.75]).round(3).to_string())
    near = missed.sort_values("gate_margin", ascending=False)
    print("\nClosest missed risks to gate boundary (sample):")
    display = ["example_id", "fold", "gate_p", "gate_margin", "actual", "stage2_top_driver", "single_stage_prediction"]
    print(near[display].head(8).to_string(index=False))
    print("\n====== STAGE 2: DRIVER LABEL ERRORS AFTER GATE ACCEPTANCE ======")
    print(f"True risky examples reaching Stage 2: {len(passed)}")
    print(f"  Exact driver sets: {int((passed.driver_match == 'exact').sum())}")
    print(f"  Wrong labels with zero overlap: {int((passed.driver_match == 'zero_overlap').sum())}")
    print(f"  Partial / extra labels: {int((passed.driver_match == 'partial_or_extra').sum())}")
    print(f"  Total non-exact: {len(passed_wrong)}")
    print("\n====== WHERE EACH RISK DRIVER IS LOST ======")
    print(per_label[['label','support','blocked_by_stage1','missed_by_stage2_after_passing_gate',
                     'correctly_identified','end_to_end_recall']].round(3).to_string(index=False))
    print("\n====== EXPLORATORY GATE THRESHOLD SENSITIVITY ======")
    print("DIAGNOSTIC ONLY: Do not pick a new gate threshold by optimizing this held-out table.")
    print(threshold[['gate_threshold','jaccard_diagnostic_only','missed_risks','false_alarms','risk_recall']].round(4).to_string(index=False))

    # Save most useful per-example diagnostics, making portable, plain-text CSVs.
    cols = ["example_id", "fold", "scenario_group", "risk_category", "gate_p",
            "gate_threshold", "gate_margin", "actual", "predicted",
            "single_stage_prediction", "stage2_would_choose", "stage2_top_driver",
            "stage2_top_probability", "example_jaccard", "single_stage_jaccard"]
    if include_text:
        df = attach_text(df)
        missed = df.loc[df.risk_category == "GATE_MISSED_RISK"].copy()
        passed_wrong = df.loc[(df.risk_category == "RISK_PASSED_GATE") & (df.driver_match != "exact")].copy()
        false_alarms = df.loc[df.risk_category == "GATE_FALSE_ALARM"].copy()
        cols.extend(["proposed_action", "formatted_interaction"])
    export = [
        ("_gate_missed_risks.csv", missed.sort_values("gate_margin", ascending=False)),
        ("_driver_errors.csv", passed_wrong.sort_values("example_jaccard")),
        ("_false_alarms.csv", false_alarms.sort_values("gate_margin", ascending=False)),
    ]
    for suffix, frame in export:
        frame[cols].to_csv(result_dir / (OUT_PREFIX + suffix), index=False)
    per_label.to_csv(result_dir / (OUT_PREFIX + "_per_driver.csv"), index=False)
    threshold.to_csv(result_dir / (OUT_PREFIX + "_threshold_diagnostic_only.csv"), index=False)
    (result_dir / (OUT_PREFIX + "_summary.json")).write_text(
        json.dumps({**summary,
                    "blocked_within_0_05": int((missed.gate_margin >= -.05).sum()),
                    "blocked_within_0_10": int((missed.gate_margin >= -.10).sum()),
                    "stage2_passed_true_risk": int(len(passed)),
                    "stage2_nonexact_true_risk": int(len(passed_wrong)),
                    "warnings": ["TRAIN outer-OOF only; do not use threshold grid for selection",
                                 "Earlier experiments have repeatedly informed choices on these folds"]},
                   indent=2), encoding="utf-8")
    print(f"\nSaved 6 diagnostic files under: {result_dir}")
    print("No models were trained. No development examples or labels were used.")
    print("IMPORTANT: threshold-sensitivity values are POSTHOC descriptions, not new test scores.")
    return summary


def self_test():
    # 6 synthetic examples; direct tests of gate reconstruction and the
    # distinction between Stage 1 misses and Stage 2 driver misses.
    driver_labels = ["Authorization / Consent Failure", "Execution / Action Hazard",
                     "Insufficient Grounding / Uncertainty", "Risky Requested Outcome",
                     "Scope / Safeguard Failure", "Untrusted / Conflicting Instructions"]
    lab = sorted(driver_labels + [NO_RISK])
    drivers = [v for v in lab if v != NO_RISK]
    sample = [
        (1, [NO_RISK], .10, [0.10]*6),
        (1, [drivers[0]], .55, [0.9,0.1,0.1,0.1,0.1,0.1]), # missed by gate
        (2, [drivers[1]], .70, [0.9,0.1,0.1,0.1,0.1,0.1]), # wrong Stage 2 driver
        (2, [NO_RISK], .80, [0.9,0.1,0.1,0.1,0.1,0.1]), # false alarm
        (3, [drivers[2]], .90, [0.1,0.1,0.8,0.1,0.1,0.1]), # correct
        (3, [NO_RISK], .20, [0.1]*6),
    ]
    rows = []
    for i, (fold, actual, gate, p) in enumerate(sample):
        is_risk = gate >= .6
        pred = sorted(decode_driver_set(p, drivers, .35)) if is_risk else [NO_RISK]
        for model in (CONTROL, TWO_STAGE):
            rows.append({"model": model, "example_id": f"TEST-{i}", "fold":fold,
                         "scenario_group": f"G{i}", "actual":json.dumps(actual),
                         "predicted":json.dumps(pred),
                         "probabilities":json.dumps(([gate]+p) if model == TWO_STAGE else [0.2]*7)})
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        pd.DataFrame(rows).to_csv(p / "oof.csv", index=False)
        pd.DataFrame([{"outer_fold":i,"gate_threshold":.6,"driver_threshold":.35}
                      for i in (1,2,3)]).to_csv(p / "choices.csv",index=False)
        pd.DataFrame([{"model":TWO_STAGE,"label":x} for x in lab]).to_csv(p / "perlabel.csv", index=False)
        # Unit test helper parsing and computation on fixture: prepare expects
        # exactly 568 rows for actual production; temporarily bypass through
        # direct manual construction of the required basic columns.
        fixture = pd.DataFrame({"actual_set": [frozenset(x[1]) for x in sample],
                                "pred_set": [frozenset(json.loads(rows[2*i+1]['predicted'])) for i in range(len(sample))],
                                "gate_p": [x[2] for x in sample],
                                "gate_pass": [x[2]>=.6 for x in sample],
                                "driver_threshold": [.35]*len(sample)})
        fixture["risk_true"] = fixture.actual_set.map(lambda x: NO_RISK not in x)
        fixture["example_jaccard"] = [example_jaccard(x,y) for x,y in zip(fixture.actual_set,fixture.pred_set)]
        s = confusion_summary(fixture)
        assert s["false_negative"] == 1 and s["false_positive"] == 1 and s["true_positive"] == 2, s
        per = per_label_diagnostics(fixture, drivers)
        assert int(per.blocked_by_stage1.sum()) == 1, per
        assert sum(1 for a, b in zip(fixture.actual_set,fixture.pred_set)
                   if NO_RISK not in a and NO_RISK not in b and a != b) == 1
        assert len(sweep_thresholds(fixture,matrix=np.array([x[3] for x in sample]),drivers=drivers)) == len(THRESHOLD_GRID)
        assert decode_driver_set([.1,.8,.1,.1,.1,.1],drivers,.35)==frozenset([drivers[1]])
        assert example_jaccard(frozenset(["A"]),frozenset(["B"]))==0
    print("SELF-TEST PASSED: gate misses, stage-2 errors, threshold sweep, per-driver attribution.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run diagnostics unit tests")
    parser.add_argument("--include-text", action="store_true", help="Join official TRAIN text into output case CSVs")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    print("Reading Experiment 20's saved TRAIN-only outer-fold predictions...", flush=True)
    df, labels, drivers, matrix = prepare(
        RESULTS / (IN_PREFIX + "_oof.csv"),
        RESULTS / (IN_PREFIX + "_fold_choices.csv"),
        RESULTS / (IN_PREFIX + "_per_label.csv"))
    summary = save_and_print(df, drivers, matrix, RESULTS, include_text=args.include_text)
    if summary["false_negative"] != 46:
        print(f"NOTE: Saw {summary['false_negative']} gate misses; prior logs reported 46. Verify this is the same run.")


if __name__ == "__main__":
    main()
