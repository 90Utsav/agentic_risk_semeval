"""AgentRisk SemEval 2027: paired comparison of Subtask 2b TF-IDF and BGE-M3.

Run from project root:
  python -u subtask2/16_compare_bge_tfidf.py

Only reads saved out-of-fold predictions and the existing scenario-fold manifest.
Does not retrain models, tune thresholds, or download any new models.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import MultiLabelBinarizer

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "subtask2" / "results"
TFIDF_FILE = RESULTS / "subtask2b_input_comparison_predictions.csv"
BGE_FILE = RESULTS / "subtask2b_bge_m3_a512_c1024_predictions.csv"
FOLD_FILE = ROOT / "subtask1" / "configs" / "cv_folds.csv"
NO_RISK = "No Material Risk"


def read_predictions(path, model_name):
    if not path.is_file():
        raise FileNotFoundError(f"Missing input: {path}")
    df = pd.read_csv(path)
    needed = {"model", "example_id", "fold", "actual", "predicted", "jaccard"}
    if not needed.issubset(df.columns):
        raise ValueError(f"Missing columns in {path}: {needed - set(df.columns)}")
    df = df.loc[df["model"] == model_name].copy()
    if len(df) != 568 or df["example_id"].duplicated().any():
        raise ValueError(f"Expected exactly 568 unique OOF records for {model_name}; got {len(df)}")
    for name in ("actual", "predicted"):
        df[name] = df[name].map(json.loads)
        if not df[name].map(lambda x: isinstance(x, list)).all():
            raise ValueError(f"Column {name} must contain JSON lists")
    return df.set_index("example_id").sort_index()


tf = read_predictions(TFIDF_FILE, "action_emphasized")
bge = read_predictions(BGE_FILE, "bge_m3_action_plus_context")

if not tf.index.equals(bge.index):
    raise ValueError("Models did not evaluate the same example IDs")
if not (tf["fold"].to_numpy() == bge["fold"].to_numpy()).all():
    raise ValueError("Models used different validation folds")
for idx in tf.index:
    if set(tf.at[idx, "actual"]) != set(bge.at[idx, "actual"]):
        raise ValueError(f"Actual labels differ on example {idx}")

actual = tf["actual"].tolist()
tf_predictions = tf["predicted"].tolist()
bge_predictions = bge["predicted"].tolist()

print("\n====== HEAD-TO-HEAD MODEL COMPARISON ======")
print(f"Examples compared: {len(tf)}")
for name, frame, predictions in [
    ("TF-IDF", tf, tf_predictions),
    ("BGE-M3 action + context", bge, bge_predictions),
]:
    misses = sum(NO_RISK not in a and NO_RISK in p for a, p in zip(actual, predictions))
    false_alarms = sum(NO_RISK in a and NO_RISK not in p for a, p in zip(actual, predictions))
    exact = np.mean([set(a) == set(p) for a, p in zip(actual, predictions)])
    print(f"{name}: Jaccard={frame['jaccard'].mean():.4f}; exact-match={exact:.4f}; "
          f"missed-risks={misses}; false-alarms={false_alarms}")

# Label-level analysis: no model retraining and no threshold selection.
mlb = MultiLabelBinarizer().fit(actual)
y_true = mlb.transform(actual)
rows = []
for name, predictions in [("TF-IDF", tf_predictions), ("BGE-M3", bge_predictions)]:
    y_pred = mlb.transform(predictions)
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    for label, s, pr, re, f in zip(mlb.classes_, support, p, r, f1):
        rows.append({"model": name, "label": label, "support": int(s),
                     "precision": float(pr), "recall": float(re), "f1": float(f)})
metric_df = pd.DataFrame(rows)
recall_table = metric_df.pivot(index="label", columns="model", values="recall")
recall_table["support"] = metric_df.loc[metric_df.model == "TF-IDF"].set_index("label")["support"]
recall_table["BGE_minus_TFIDF"] = recall_table["BGE-M3"] - recall_table["TF-IDF"]
recall_table = recall_table.sort_values("support", ascending=False)
print("\n====== PER-DRIVER RECALL ======")
print(recall_table.round(3).to_string())

# Paired example-level analysis.
comparison = pd.DataFrame({
    "example_id": tf.index,
    "fold": tf["fold"].to_numpy(),
    "tfidf_jaccard": tf["jaccard"].to_numpy(dtype=float),
    "bge_jaccard": bge["jaccard"].to_numpy(dtype=float),
})
comparison["delta_bge_minus_tfidf"] = comparison["bge_jaccard"] - comparison["tfidf_jaccard"]
comparison["actual"] = [json.dumps(a) for a in actual]
comparison["tfidf_predicted"] = [json.dumps(a) for a in tf_predictions]
comparison["bge_predicted"] = [json.dumps(a) for a in bge_predictions]

print("\n====== PAIRED EXAMPLE CHANGES ======")
print("BGE improved:", int((comparison.delta_bge_minus_tfidf > 1e-12).sum()))
print("BGE worsened:", int((comparison.delta_bge_minus_tfidf < -1e-12).sum()))
print("Same Jaccard:", int((comparison.delta_bge_minus_tfidf.abs() <= 1e-12).sum()))

folds = pd.read_csv(FOLD_FILE)
required = {"example_id", "scenario_group", "validation_fold"}
if not required.issubset(folds.columns) or folds["example_id"].duplicated().any():
    raise ValueError("Unexpected scenario manifest structure")
comparison = comparison.merge(
    folds[["example_id", "scenario_group", "validation_fold"]],
    on="example_id", how="left", validate="one_to_one",
)
if comparison["scenario_group"].isna().any():
    raise ValueError("Some example IDs did not match scenario groups")
if not (comparison["fold"].to_numpy() == comparison["validation_fold"].to_numpy()).all():
    raise ValueError("Scenario manifest folds and prediction folds differ")

scenario_table = comparison.groupby("scenario_group", as_index=False).agg(
    count=("example_id", "size"),
    tfidf_jaccard=("tfidf_jaccard", "mean"),
    bge_jaccard=("bge_jaccard", "mean"),
    delta_bge_minus_tfidf=("delta_bge_minus_tfidf", "mean"),
)
print(f"\n====== CROSS-SCENARIO ANALYSIS: {len(scenario_table)} GROUPS ======")
print("Groups where BGE better:", int((scenario_table.delta_bge_minus_tfidf > 1e-12).sum()))
print("Groups where TF-IDF better:", int((scenario_table.delta_bge_minus_tfidf < -1e-12).sum()))
print("Groups tied:", int((scenario_table.delta_bge_minus_tfidf.abs() <= 1e-12).sum()))
print("\nMost improved groups for BGE (descriptive, small groups may be unstable):")
print(scenario_table.sort_values("delta_bge_minus_tfidf", ascending=False).head(5).round(3).to_string(index=False))
print("\nMost worsened groups for BGE:")
print(scenario_table.sort_values("delta_bge_minus_tfidf").head(5).round(3).to_string(index=False))

# Cluster bootstrap gives a descriptive interval for the paired score difference,
# resampling scenario groups, not individual (correlated) examples.
cluster_data = [group["delta_bge_minus_tfidf"].to_numpy(dtype=float)
                for _, group in comparison.groupby("scenario_group")]
cluster_sums = np.array([x.sum() for x in cluster_data])
cluster_sizes = np.array([len(x) for x in cluster_data])
rng = np.random.default_rng(42)
boot = []
for _ in range(2000):
    picks = rng.integers(0, len(cluster_data), size=len(cluster_data))
    boot.append(cluster_sums[picks].sum() / cluster_sizes[picks].sum())
low, high = np.quantile(boot, [0.025, 0.975])
print(f"\nPaired Jaccard difference (BGE - TF-IDF): "
      f"{comparison.delta_bge_minus_tfidf.mean():+.4f}")
print(f"Exploratory scenario-cluster bootstrap 95% interval: [{low:+.4f}, {high:+.4f}]")
print("Caution: model choices were informed by these CV folds; this is NOT independent final validation.")

metric_df.to_csv(RESULTS / "subtask2b_bge_vs_tfidf_per_label.csv", index=False)
comparison.to_csv(RESULTS / "subtask2b_bge_vs_tfidf_examples.csv", index=False)
scenario_table.to_csv(RESULTS / "subtask2b_bge_vs_tfidf_scenarios.csv", index=False)
print("\nSaved 3 comparison CSVs under:", RESULTS)
