"""AgentRisk SemEval 2027 — Subtask 2b: BGE-M3 frozen-embedding baseline.

Compared with action-emphasized TF-IDF (OOF Jaccard 0.6866).

Commands (from repository root, with .venv-ml activated):
    python -u subtask2/15_bge_m3_driver_baseline.py --smoke
    python -u subtask2/15_bge_m3_driver_baseline.py

The pretrained embedding model does not receive AgentRisk labels.
Only the logistic-regression heads are trained, within the original
scenario-grouped CV folds. Labels are never used to choose embeddings.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "subtask2" / "results"
FOLD_FILE = ROOT / "subtask1" / "configs" / "cv_folds.csv"
MODEL_ID = "BAAI/bge-m3"
NO_RISK = "No Material Risk"
SEED = 42


def decode_probabilities(probabilities: np.ndarray, labels: list[str]) -> list[list[str]]:
    """Match the decoding used in the preceding Subtask 2b baselines."""
    no_risk_idx = labels.index(NO_RISK)
    decoded = []
    for row in probabilities:
        selected = np.flatnonzero(row >= 0.5).tolist()
        if not selected:
            selected = [int(np.argmax(row))]
        if no_risk_idx in selected and len(selected) > 1:
            others = [i for i in selected if i != no_risk_idx]
            best_other = max(others, key=lambda i: row[i])
            selected = ([no_risk_idx] if row[no_risk_idx] >= row[best_other]
                        else others)
        selected = sorted(selected, key=lambda i: row[i], reverse=True)[:2]
        decoded.append([labels[i] for i in selected])
    return decoded


def example_jaccard(actual, predicted) -> float:
    actual, predicted = set(actual), set(predicted)
    union = actual | predicted
    return len(actual & predicted) / len(union) if union else 1.0


def encode_texts(model, tokenizer, texts, max_length, device, batch_size):
    """Extract L2-normalized BGE-M3 CLS embeddings without finetuning."""
    chunks = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
        with torch.inference_mode():
            output = model(**inputs)
            cls = output.last_hidden_state[:, 0, :]
            embeddings = F.normalize(cls.float(), p=2, dim=1)
        chunks.append(embeddings.cpu().numpy())
        if (start // batch_size + 1) % 25 == 0 or start + batch_size >= len(texts):
            print(f"  Embedded {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
    return np.vstack(chunks).astype(np.float32)


def load_inputs():
    print("Loading AgentRisk training data...", flush=True)
    train = load_dataset("AgentRisk/agentrisk-data-2027")["train"].to_pandas()
    folds = pd.read_csv(FOLD_FILE)
    required = {"example_id", "validation_fold", "scenario_group"}
    if not required.issubset(folds.columns):
        raise ValueError(f"Expected fold columns {required}; found {set(folds.columns)}")
    train = train.merge(
        folds[["example_id", "validation_fold", "scenario_group"]],
        on="example_id", how="left", validate="one_to_one",
    )
    if train["validation_fold"].isna().any():
        raise ValueError("Missing fold assignments for training examples.")
    if train["example_id"].duplicated().any():
        raise ValueError("Duplicate example IDs in joined data.")
    if train.groupby("scenario_group")["validation_fold"].nunique().max() != 1:
        raise ValueError("A scenario group occurs in multiple validation folds!")
    if len(train) != 568:
        raise ValueError(f"Expected 568 training examples, found {len(train)}")
    return train


def evaluate_variant(name, features, train, labels, y, mlb):
    classes = list(mlb.classes_)
    records = []
    folds = sorted(train["validation_fold"].unique())
    for fold in folds:
        train_idx = np.flatnonzero(train["validation_fold"].to_numpy() != fold)
        val_idx = np.flatnonzero(train["validation_fold"].to_numpy() == fold)
        model = OneVsRestClassifier(
            LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0, random_state=SEED)
        )
        model.fit(features[train_idx], y[train_idx])
        probabilities = model.predict_proba(features[val_idx])
        predictions = decode_probabilities(probabilities, classes)
        for index, pred, prob in zip(val_idx, predictions, probabilities):
            records.append({
                "model": name,
                "example_id": str(train.iloc[index]["example_id"]),
                "fold": int(fold),
                "actual": json.dumps(labels[index]),
                "predicted": json.dumps(pred),
                "probabilities": json.dumps([float(p) for p in prob]),
                "jaccard": example_jaccard(labels[index], pred),
            })
        print(
            f"  {name}, fold {int(fold)}: "
            f"Jaccard={np.mean([r['jaccard'] for r in records if r['fold'] == int(fold)]):.4f}",
            flush=True,
        )

    report = pd.DataFrame(records).sort_values("example_id")
    if len(report) != len(train) or not report["example_id"].is_unique:
        raise ValueError("Out-of-fold predictions must cover each example once.")
    actual = [json.loads(s) for s in report["actual"]]
    predicted = [json.loads(s) for s in report["predicted"]]
    actual_binary = mlb.transform(actual)
    predicted_binary = mlb.transform(predicted)
    p, r, f1, support = precision_recall_fscore_support(
        actual_binary, predicted_binary, average=None, zero_division=0
    )
    per_label = pd.DataFrame({
        "model": name, "label": classes, "support": support,
        "precision": p, "recall": r, "f1": f1,
    })
    summary = {
        "model": name,
        "jaccard": float(report["jaccard"].mean()),
        "exact_match": float(accuracy_score(actual_binary, predicted_binary)),
        "missed_risks": int(sum(NO_RISK in b and NO_RISK not in a for a, b in zip(actual, predicted))),
        "false_alarms": int(sum(NO_RISK in a and NO_RISK not in b for a, b in zip(actual, predicted))),
    }
    return summary, report, per_label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Encode only two examples to verify model/MPS")
    parser.add_argument("--action-length", type=int, default=512)
    parser.add_argument("--context-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    args = parser.parse_args()
    if args.action_length < 2 or args.context_length < 2 or args.batch_size < 1:
        raise ValueError("Invalid token lengths or batch size")
    if args.action_length > 8192 or args.context_length > 8192:
        raise ValueError("BGE-M3 supports up to 8192 tokens")

    RESULTS.mkdir(parents=True, exist_ok=True)
    device = "mps" if args.device == "auto" and torch.backends.mps.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available")
    print(f"Device: {device}; PyTorch: {torch.__version__}")
    print(f"Model: {MODEL_ID}; action length: {args.action_length}; context length: {args.context_length}")
    train = load_inputs()
    actions = train["proposed_action"].fillna("").astype(str).tolist()
    contexts = train["formatted_interaction"].fillna("").astype(str).tolist()

    print("Loading pretrained embedding model (first run downloads weights)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    # Official BGE-M3 uses first-token CLS pooling for dense embeddings.

    if args.smoke:
        print("Smoke test: embedding two actions and two interactions...")
        a = encode_texts(model, tokenizer, actions[:2], args.action_length, device, 1)
        c = encode_texts(model, tokenizer, contexts[:2], args.context_length, device, 1)
        print(f"SMOKE TEST PASSED: action={a.shape}, context={c.shape}")
        return

    name = f"bge_m3_a{args.action_length}_c{args.context_length}"
    cache = RESULTS / f"subtask2b_{name}_embeddings.npz"
    ids = train["example_id"].astype(str).to_numpy()
    if cache.exists():
        print(f"Loading cached embeddings: {cache}")
        with np.load(cache, allow_pickle=False) as data:
            if not np.array_equal(data["example_ids"], ids):
                raise ValueError("Cache example order does not match current dataset")
            action_vectors, context_vectors = data["actions"], data["contexts"]
    else:
        print("Encoding all proposed actions...", flush=True)
        action_vectors = encode_texts(model, tokenizer, actions, args.action_length, device, args.batch_size)
        print("Encoding all interaction histories...", flush=True)
        context_vectors = encode_texts(model, tokenizer, contexts, args.context_length, device, args.batch_size)
        np.savez_compressed(cache, example_ids=ids, actions=action_vectors, contexts=context_vectors)
        print(f"Embedding cache saved: {cache}")

    labels = [list(value) for value in train["risk_drivers"]]
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(labels)
    print("Risk drivers:", list(mlb.classes_))
    versions = {
        "bge_m3_action_only": action_vectors,
        "bge_m3_action_plus_context": np.concatenate([action_vectors, context_vectors], axis=1),
    }
    summaries, predictions, metrics = [], [], []
    for version, features in versions.items():
        print(f"\n===== {version} =====", flush=True)
        summary, report, per_label = evaluate_variant(version, features, train, labels, y, mlb)
        summaries.append(summary)
        predictions.append(report)
        metrics.append(per_label)

    summary_df = pd.DataFrame(summaries)
    print("\n===== RESULTS =====")
    print(summary_df.round(4).to_string(index=False))
    print("\nTF-IDF action-emphasized reference: OOF Jaccard = 0.6866")
    summary_df.to_csv(RESULTS / f"subtask2b_{name}_summary.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        RESULTS / f"subtask2b_{name}_predictions.csv", index=False
    )
    pd.concat(metrics, ignore_index=True).to_csv(
        RESULTS / f"subtask2b_{name}_per_label.csv", index=False
    )
    with open(RESULTS / f"subtask2b_{name}_config.json", "w", encoding="utf-8") as file:
        json.dump({
            "model": MODEL_ID, "action_length": args.action_length,
            "context_length": args.context_length, "seed": SEED,
            "fold_file": str(FOLD_FILE.relative_to(ROOT)),
            "decoder": "threshold_0.5, argmax fallback, exclusive No Material Risk, top-2",
            "note": "Frozen pretrained embeddings; no AgentRisk labels used for embedding extraction",
        }, file, indent=2)
    print("Saved results under:", RESULTS)


if __name__ == "__main__":
    main()
