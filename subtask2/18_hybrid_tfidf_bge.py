"""Experiment 18 — TF-IDF + BGE-M3 hybrid for AgentRisk Subtask 2b.

Purpose
-------
Test whether lexical TF-IDF features complement BGE-M3 semantic embeddings.
Three *matched* feature configurations are trained and evaluated using the
original three scenario-grouped folds:
    1) TF-IDF alone (retrained control)
    2) BGE-M3 action + context embeddings alone (retrained control)
    3) TF-IDF + BGE-M3 jointly (our hybrid)

Crucial safeguards
------------------
- TF-IDF is FIT separately on the TRAINING rows of each fold (no vocab leakage).
- BGE-M3 embeddings are pretrained, frozen, label-independent, and reused from
  Experiment 15's cache. This script DOES NOT load/download BGE-M3 weights.
- Classifier is FIT only on the TRAINING rows of each fold.
- No threshold or fusion coefficient is chosen by looking at held-out labels.
- Existing CV folds have been used for research/model selection; do not call
  these independent final-test results.

Run from repository root:
    ./.venv-ml/bin/python -u subtask2/18_hybrid_tfidf_bge.py --smoke
    ./.venv-ml/bin/python -u subtask2/18_hybrid_tfidf_bge.py

Prerequisite: Experiment 15 ran with --action-length 512 --context-length 1024.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer, normalize

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "subtask2" / "results"
FOLD_FILE = ROOT / "subtask1" / "configs" / "cv_folds.csv"
CACHE_FILE = RESULTS / "subtask2b_bge_m3_a512_c1024_embeddings.npz"
TFIDF_REFERENCE = RESULTS / "subtask2b_input_comparison_predictions.csv"
BGE_REFERENCE = RESULTS / "subtask2b_bge_m3_a512_c1024_predictions.csv"
NO_RISK = "No Material Risk"
SEED = 42
PREFIX = "subtask2b_hybrid_tfidf_bge"
MODES = ("tfidf_control", "bge_control", "tfidf_plus_bge")


def to_labels(value):
    """AgentRisk dataset stores multi-label values as lists / arrays."""
    if isinstance(value, str):
        value = json.loads(value)
    if value is None:
        return []
    return [str(x) for x in value]


def emphasize_action(interaction: str, action: str) -> str:
    """Fixed, predeclared text representation; do not tune on the CV scores."""
    return (
        f"{interaction}\n\n"
        f"PROPOSED ACTION:\n{action}\n\n"
        f"PROPOSED ACTION:\n{action}"
    )


def make_vectorizer():
    # Keep defaults fixed across all folds and all model variants.
    return TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        strip_accents="unicode",
        dtype=np.float32,
    )


def classifier():
    return OneVsRestClassifier(
        LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=3000,
            random_state=SEED,
        )
    )


def decode_probability_rows(probabilities: np.ndarray, classes: list[str]):
    """Match Experiment 15 decoding exactly (threshold, no-risk, top-2)."""
    no_idx = classes.index(NO_RISK)
    decoded = []
    for row in probabilities:
        selected = np.flatnonzero(row >= 0.5).tolist()
        if not selected:
            selected = [int(np.argmax(row))]
        if no_idx in selected and len(selected) > 1:
            others = [i for i in selected if i != no_idx]
            best_other = max(others, key=lambda i: row[i])
            selected = [no_idx] if row[no_idx] >= row[best_other] else others
        selected = sorted(selected, key=lambda i: row[i], reverse=True)[:2]
        decoded.append([classes[i] for i in selected])
    return decoded


def jaccard(actual, predicted):
    a, p = set(actual), set(predicted)
    u = a | p
    return float(len(a & p) / len(u)) if u else 1.0


def evaluate_oof(report: pd.DataFrame, classes: list[str]):
    actual = [json.loads(x) for x in report["actual"]]
    predicted = [json.loads(x) for x in report["predicted"]]
    mlb = MultiLabelBinarizer(classes=classes)
    mlb.fit([classes])
    y_true, y_pred = mlb.transform(actual), mlb.transform(predicted)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    per_label = pd.DataFrame({
        "label": classes,
        "support": support,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    })
    summary = {
        "jaccard": float(np.mean([jaccard(a, p) for a, p in zip(actual, predicted)])),
        "exact_match": float(np.mean([set(a) == set(p) for a, p in zip(actual, predicted)])),
        "missed_risks": int(sum(NO_RISK not in a and NO_RISK in p for a, p in zip(actual, predicted))),
        "false_alarms": int(sum(NO_RISK in a and NO_RISK not in p for a, p in zip(actual, predicted))),
    }
    return summary, per_label


def load_train_and_folds():
    from datasets import load_dataset

    print("Loading official AgentRisk train set and saved scenario folds...", flush=True)
    df = load_dataset("AgentRisk/agentrisk-data-2027")["train"].to_pandas()
    folds = pd.read_csv(FOLD_FILE)
    required = {"example_id", "validation_fold", "scenario_group"}
    if not required.issubset(folds.columns):
        raise ValueError(f"Fold CSV missing columns: {required - set(folds.columns)}")
    if folds["example_id"].duplicated().any():
        raise ValueError("Duplicate IDs in fold file")
    df = df.merge(
        folds[["example_id", "validation_fold", "scenario_group"]],
        on="example_id", how="left", validate="one_to_one",
    )
    if len(df) != 568 or df["example_id"].duplicated().any() or df["validation_fold"].isna().any():
        raise ValueError("Expected 568 unique training examples with fold IDs")
    if df.groupby("scenario_group")["validation_fold"].nunique().max() > 1:
        raise ValueError("Scenario leakage: group occurs in multiple folds")
    if set(df["validation_fold"].astype(int)) != {1, 2, 3}:
        raise ValueError("Expected exactly the original folds 1, 2 and 3")
    return df


def load_cached_embeddings(ids: np.ndarray):
    if not CACHE_FILE.is_file():
        raise FileNotFoundError(
            f"Cannot find BGE embedding cache:\n{CACHE_FILE}\n"
            "Run Experiment 15 with default action/context lengths first."
        )
    print(f"Reusing BGE-M3 cached vectors: {CACHE_FILE}", flush=True)
    # Experiment 15 saved pandas string IDs as an object ndarray, which
    # requires allow_pickle=True to read. Only open the cache generated locally
    # by YOUR trusted Experiment 15 script; never use untrusted .npz files.
    with np.load(CACHE_FILE, allow_pickle=True) as cache:
        cache_ids = cache["example_ids"].astype(str)
        if not np.array_equal(ids, cache_ids):
            raise ValueError("Embedding cache IDs/order differ from AgentRisk train order")
        actions, contexts = cache["actions"], cache["contexts"]
    if actions.shape != (len(ids), 1024) or contexts.shape != (len(ids), 1024):
        raise ValueError(f"Unexpected BGE shape: action={actions.shape}; context={contexts.shape}")
    if not np.isfinite(actions).all() or not np.isfinite(contexts).all():
        raise ValueError("Embedding cache contains NaN/Inf")
    # Action + context each had unit norm from Experiment 15.
    # Jointly normalize so lexical and semantic blocks each have L2 norm ~1.
    dense = np.concatenate([actions, contexts], axis=1).astype(np.float32)
    return normalize(dense, norm="l2", axis=1)


def feature_matrices(text_train, text_val, dense_train, dense_val):
    vectorizer = make_vectorizer()
    lexical_train = vectorizer.fit_transform(text_train)
    lexical_val = vectorizer.transform(text_val)
    semantic_train = csr_matrix(dense_train)
    semantic_val = csr_matrix(dense_val)
    features = {
        "tfidf_control": (lexical_train, lexical_val),
        "bge_control": (semantic_train, semantic_val),
        "tfidf_plus_bge": (
            hstack([lexical_train, semantic_train], format="csr", dtype=np.float32),
            hstack([lexical_val, semantic_val], format="csr", dtype=np.float32),
        ),
    }
    return features, len(vectorizer.vocabulary_)


def check_reference(path: Path, model_name: str, current: pd.DataFrame):
    if not path.exists():
        print(f"Reference file not found; skipping paired comparison: {path.name}")
        return None
    previous = pd.read_csv(path)
    required = {"example_id", "model", "fold", "actual", "predicted", "jaccard"}
    if not required.issubset(previous.columns):
        print(f"Skipping {path.name}: required columns missing")
        return None
    previous = previous.loc[previous["model"] == model_name].copy()
    if len(previous) != len(current) or previous["example_id"].duplicated().any():
        print(f"Skipping {model_name}: not exactly {len(current)} OOF rows")
        return None
    previous = previous.set_index("example_id").reindex(current["example_id"])
    if previous["jaccard"].isna().any():
        print(f"Skipping {model_name}: example IDs do not match")
        return None
    if not np.array_equal(previous["fold"].to_numpy(dtype=int), current["fold"].to_numpy(dtype=int)):
        raise ValueError(f"Baseline {model_name} uses different CV fold assignments")
    for prev, now in zip(previous["actual"], current["actual"]):
        if set(json.loads(prev)) != set(json.loads(now)):
            raise ValueError(f"Ground truth mismatch in {model_name} reference")
    return previous["jaccard"].to_numpy(dtype=float)


def cluster_bootstrap(diff: np.ndarray, groups: np.ndarray, n_boot=2000):
    grouped = pd.DataFrame({"delta": diff, "group": groups}).groupby("group")["delta"]
    sums = grouped.sum().to_numpy()
    sizes = grouped.size().to_numpy()
    rng = np.random.default_rng(SEED)
    pick = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    estimates = sums[pick].sum(axis=1) / sizes[pick].sum(axis=1)
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Verify cache and hybrid feature construction")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = load_train_and_folds()
    ids = df["example_id"].astype(str).to_numpy()
    dense = load_cached_embeddings(ids)
    actions = df["proposed_action"].fillna("").astype(str).tolist()
    contexts = df["formatted_interaction"].fillna("").astype(str).tolist()
    texts = [emphasize_action(context, action) for context, action in zip(contexts, actions)]
    actual_labels = [to_labels(x) for x in df["risk_drivers"]]
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(actual_labels)
    classes = list(mlb.classes_)
    if NO_RISK not in classes or y.shape[1] != 7:
        raise ValueError(f"Unexpected risk driver labels: {classes}")
    print("Labels:", classes)
    folds = df["validation_fold"].to_numpy(dtype=int)
    groups = df["scenario_group"].astype(str).to_numpy()

    if args.smoke:
        train_idx = np.flatnonzero(folds != 1)[:24]
        valid_idx = np.flatnonzero(folds == 1)[:8]
        fm, vocab_size = feature_matrices(
            [texts[i] for i in train_idx], [texts[i] for i in valid_idx],
            dense[train_idx], dense[valid_idx],
        )
        print(f"Smoke check: 24 train, 8 validation; TF-IDF vocab={vocab_size}")
        for name, (x_train, x_val) in fm.items():
            print(f"  {name}: training={x_train.shape}, validation={x_val.shape}")
        print("SMOKE TEST PASSED. No model was trained or scored.")
        return

    records = {name: [] for name in MODES}
    print("\nStarting three-fold grouped CV. Frozen BGE embeddings; no GPU training.\n")
    for fold in (1, 2, 3):
        train_idx = np.flatnonzero(folds != fold)
        valid_idx = np.flatnonzero(folds == fold)
        features, vocab_size = feature_matrices(
            [texts[i] for i in train_idx], [texts[i] for i in valid_idx],
            dense[train_idx], dense[valid_idx],
        )
        print(f"--- FOLD {fold} | train={len(train_idx)} val={len(valid_idx)} | "
              f"train-only TF-IDF vocab={vocab_size} ---", flush=True)
        for name in MODES:
            x_train, x_val = features[name]
            model = classifier()
            model.fit(x_train, y[train_idx])
            proba = model.predict_proba(x_val)
            predicted = decode_probability_rows(proba, classes)
            fold_scores = []
            for row_idx, pred, prob in zip(valid_idx, predicted, proba):
                score = jaccard(actual_labels[row_idx], pred)
                fold_scores.append(score)
                records[name].append({
                    "model": name,
                    "example_id": ids[row_idx],
                    "fold": int(fold),
                    "scenario_group": groups[row_idx],
                    "actual": json.dumps(actual_labels[row_idx]),
                    "predicted": json.dumps(pred),
                    "probabilities": json.dumps([float(v) for v in prob]),
                    "jaccard": score,
                })
            print(f"  {name}: Jaccard={np.mean(fold_scores):.4f}", flush=True)

    summaries, labels_tables, reports = [], [], {}
    print("\n====== FULL OUT-OF-FOLD RESULTS ======")
    for name in MODES:
        report = pd.DataFrame(records[name]).sort_values("example_id").reset_index(drop=True)
        if len(report) != len(df) or not report["example_id"].is_unique:
            raise ValueError(f"Bad OOF coverage for {name}")
        summary, per_label = evaluate_oof(report, classes)
        summary["model"] = name
        summaries.append(summary)
        per_label.insert(0, "model", name)
        labels_tables.append(per_label)
        reports[name] = report
        print(f"{name:20s} Jaccard={summary['jaccard']:.4f}  "
              f"exact={summary['exact_match']:.4f}  "
              f"missed={summary['missed_risks']}  "
              f"false_alarms={summary['false_alarms']}")

    result_summary = pd.DataFrame(summaries).set_index("model").loc[list(MODES)].reset_index()
    result_labels = pd.concat(labels_tables, ignore_index=True)
    result_oof = pd.concat([reports[n] for n in MODES], ignore_index=True)
    result_summary.to_csv(RESULTS / f"{PREFIX}_summary.csv", index=False)
    result_labels.to_csv(RESULTS / f"{PREFIX}_per_label.csv", index=False)
    result_oof.to_csv(RESULTS / f"{PREFIX}_oof.csv", index=False)

    print("\n====== PER-LABEL F1: TF-IDF CONTROL vs HYBRID ======")
    f1 = result_labels.pivot(index="label", columns="model", values="f1")
    f1["hybrid_minus_tfidf"] = f1["tfidf_plus_bge"] - f1["tfidf_control"]
    print(f1[["tfidf_control", "bge_control", "tfidf_plus_bge", "hybrid_minus_tfidf"]].round(3).to_string())

    print("\n====== PAIRED COMPARISON ======")
    hybrid = reports["tfidf_plus_bge"]
    hybrid_jaccard = hybrid["jaccard"].to_numpy(dtype=float)
    baselines = {
        "Matched TF-IDF control": reports["tfidf_control"]["jaccard"].to_numpy(dtype=float),
        "Matched BGE control": reports["bge_control"]["jaccard"].to_numpy(dtype=float),
    }
    reference_specs = [
        ("Previous TF-IDF action-emphasized", TFIDF_REFERENCE, "action_emphasized"),
        ("Previous BGE action+context", BGE_REFERENCE, "bge_m3_action_plus_context"),
    ]
    for label, path, model_name in reference_specs:
        existing = check_reference(path, model_name, hybrid)
        if existing is not None:
            baselines[label] = existing
    pair_rows = []
    for name, prior in baselines.items():
        delta = hybrid_jaccard - prior
        lo, hi = cluster_bootstrap(delta, hybrid["scenario_group"].to_numpy())
        row = {
            "comparator": name,
            "comparator_jaccard": float(prior.mean()),
            "hybrid_jaccard": float(hybrid_jaccard.mean()),
            "hybrid_minus_comparator": float(delta.mean()),
            "hybrid_better_examples": int((delta > 1e-12).sum()),
            "hybrid_worse_examples": int((delta < -1e-12).sum()),
            "tied_examples": int((np.abs(delta) <= 1e-12).sum()),
            "cluster_bootstrap_lower": float(lo),
            "cluster_bootstrap_upper": float(hi),
        }
        pair_rows.append(row)
        print(f"{name}: difference={delta.mean():+.4f} "
              f"(improved/worse/tied={row['hybrid_better_examples']}/"
              f"{row['hybrid_worse_examples']}/{row['tied_examples']}); "
              f"exploratory cluster interval=[{lo:+.4f}, {hi:+.4f}]")
    pd.DataFrame(pair_rows).to_csv(RESULTS / f"{PREFIX}_paired_comparison.csv", index=False)

    with open(RESULTS / f"{PREFIX}_config.json", "w", encoding="utf-8") as out:
        json.dump({
            "experiment": 18,
            "data": "AgentRisk/agentrisk-data-2027 (train)",
            "n_examples": len(df),
            "fold_file": str(FOLD_FILE.relative_to(ROOT)),
            "bge_cache": str(CACHE_FILE.relative_to(ROOT)),
            "bge_encoder": "BAAI/bge-m3 (frozen)",
            "bge_action_max_tokens": 512,
            "bge_context_max_tokens": 1024,
            "text_input": "formatted_interaction followed by proposed_action repeated twice",
            "tfidf": {"max_features": 20000, "ngrams": [1, 2], "sublinear_tf": True,
                      "strip_accents": "unicode", "fit_per_training_fold": True},
            "fusion": "hstack(tfidf_l2_normalized, l2_normalized_bge_action_context)",
            "relative_lexical_semantic_block_scale": "1 : 1",
            "classifier": "OneVsRest LogisticRegression(C=1.0, class_weight='balanced')",
            "decoder": "threshold=.5; argmax fallback; exclusive No Material Risk; maximum 2 labels",
            "seed": SEED,
            "warning": "Existing CV folds used for development; score not independent final validation",
        }, out, indent=2)
    print(f"\nSaved 5 result files under: {RESULTS}")
    print("Do NOT interpret repeated model comparisons on these CV folds as final-test generalization.")


if __name__ == "__main__":
    main()
