
"""
AgentRisk SemEval 2027
Experiment 2B-07

Analyze ranking quality of ModernBERT
for individual risk-driver labels.

No retraining required.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "subtask2/results"

PREDICTIONS = (
    RESULTS / "subtask2b_modernbert_1024_oof.csv"
)

CONFIG = (
    RESULTS / "subtask2b_modernbert_1024_config.json"
)

print("\nLoading ModernBERT predictions...")

df = pd.read_csv(PREDICTIONS)

with open(CONFIG, encoding="utf-8") as f:
    config = json.load(f)

labels = config["labels"]

actual = df["actual"].apply(json.loads).tolist()

probs = np.array(
    [json.loads(x) for x in df["probabilities"]],
    dtype=float
)

assert probs.shape == (len(df), len(labels))

rows = []

for i, label in enumerate(labels):

    y_true = np.array(
        [int(label in x) for x in actual]
    )

    y_score = probs[:, i]

    prevalence = float(y_true.mean())

    ap = average_precision_score(
        y_true,
        y_score
    )

    auc = roc_auc_score(
        y_true,
        y_score
    )

    rows.append({
        "label": label,
        "support": int(y_true.sum()),
        "prevalence": prevalence,
        "average_precision": ap,
        "roc_auc": auc
    })


report = pd.DataFrame(rows)

print("\n===== RISK DRIVER RANKING =====")

print(
    report.round(4).to_string(index=False)
)

report.to_csv(
    RESULTS / "subtask2b_driver_ranking.csv",
    index=False
)

print("\nResults saved successfully!")
