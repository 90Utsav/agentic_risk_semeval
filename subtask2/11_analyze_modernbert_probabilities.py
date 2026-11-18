
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "subtask2/results"

df = pd.read_csv(
    RESULTS / "subtask2b_modernbert_1024_oof.csv"
)

with open(
    RESULTS / "subtask2b_modernbert_1024_config.json",
    encoding="utf-8"
) as f:
    config = json.load(f)

labels = config["labels"]

actual = df["actual"].apply(json.loads).tolist()
predicted = df["predicted"].apply(json.loads).tolist()

probs = np.array([
    json.loads(x) for x in df["probabilities"]
])

assert probs.shape == (len(df), len(labels))

rows = []

for i, label in enumerate(labels):

    positive = np.array([
        label in a for a in actual
    ])

    positive_probs = probs[positive, i]
    negative_probs = probs[~positive, i]

    rows.append({
        "label": label,
        "support": int(positive.sum()),
        "predicted_count": sum(
            label in p for p in predicted
        ),
        "mean_positive_prob": positive_probs.mean(),
        "median_positive_prob": np.median(
            positive_probs
        ),
        "mean_negative_prob": negative_probs.mean(),
        "positives_above_0.5": int(
            (positive_probs >= 0.5).sum()
        )
    })

report = pd.DataFrame(rows)

print("\n=== PROBABILITY ANALYSIS ===")
print(report.round(3).to_string(index=False))

report.to_csv(
    RESULTS / "subtask2b_probability_analysis.csv",
    index=False
)

print("\nAnalysis complete!")
