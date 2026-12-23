"""Experiment 20 — Two-stage AgentRisk Subtask 2b risk detector.

Research question
-----------------
Does separating (1) material-risk detection from (2) risk-driver classification
improve *end-to-end* multilabel Jaccard compared with our matched single-stage
TF-IDF + BGE-M3 classifier?

This script uses ONLY AgentRisk's 568 TRAIN examples. Never reads dev labels.

Method
------
- OUTER: exactly the saved three scenario-grouped validation folds.
- INNER: three GroupKFold splits of each outer fold's training examples.
- For each inner split, TF-IDF vocabulary and all classifiers are fitted on
  INNER TRAINING examples only; no outer-held-out labels or dev labels used.
- Stage 1: binary material-risk probability, comparing lexical, semantic,
  and hybrid feature representations.
- Stage 2: 6-label classifier trained ONLY on risky training examples;
  it predicts 1 or 2 drivers if stage 1 declares material risk.
- Select stage-1 input representation, risk threshold, and global driver
  threshold using inner out-of-fold end-to-end sample-wise Jaccard.
- Refit the selected model on the entire outer training partition and score
  on that untouched outer validation partition.
- Report a MATCHED single-stage hybrid baseline with the exact same outer
  folds and preprocessing as Experiment 18.

Research caution
----------------
The three outer folds have been examined repeatedly in previous experiments.
This nested procedure prevents *within-this-experiment* calibration leakage,
but the results are still exploratory and not independent final generalization.
Do not choose another policy by inspecting dev scores.

Run from repository root:
    ./.venv-ml/bin/python -u subtask2/20_two_stage_risk_detector.py --self-test
    ./.venv-ml/bin/python -u subtask2/20_two_stage_risk_detector.py --smoke
    ./.venv-ml/bin/python -u subtask2/20_two_stage_risk_detector.py --run

Prerequisite: trusted local BGE-M3 training cache from Experiment 15.
No GPU or model download is needed; frozen cached embeddings are reused.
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
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer, normalize

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'subtask2' / 'results'
FOLDS = ROOT / 'subtask1' / 'configs' / 'cv_folds.csv'
EMBEDDINGS = RESULTS / 'subtask2b_bge_m3_a512_c1024_embeddings.npz'
EXP18_OOF = RESULTS / 'subtask2b_hybrid_tfidf_bge_oof.csv'
PREFIX = 'subtask2b_exp20_two_stage'
NO_RISK = 'No Material Risk'
SEED = 42
STAGE1_MODES = ('tfidf', 'bge', 'hybrid')
GATE_THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70)
DRIVER_THRESHOLDS = (0.35, 0.50, 0.65)
INNER_FOLDS = 3


def label_list(v):
    if isinstance(v, str):
        v = json.loads(v)
    if v is None:
        return []
    return [str(x) for x in v]


def action_emphasized(interaction, action):
    # Exactly the same text representation as Experiment 18.
    return f'{interaction}\n\nPROPOSED ACTION:\n{action}\n\nPROPOSED ACTION:\n{action}'


def vectorizer():
    return TfidfVectorizer(max_features=20000, ngram_range=(1, 2),
                           sublinear_tf=True, strip_accents='unicode',
                           dtype=np.float32)


def binary_model():
    return LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000,
                              random_state=SEED)


def driver_models(x, y):
    """Fit 6 separate balanced binary models; tolerate empty rare labels."""
    estimators = []
    if y.ndim != 2 or y.shape[1] != 6 or x.shape[0] != len(y):
        raise ValueError(f'Bad stage-2 shape: X={x.shape}, y={y.shape}')
    if x.shape[0] == 0:
        raise ValueError('No material-risk examples available to train stage 2')
    for col in range(y.shape[1]):
        unique = np.unique(y[:, col])
        if len(unique) == 1:
            # Very rare drivers can be absent from an INNER training split.
            estimators.append(float(unique[0]))
        else:
            clf = binary_model()
            clf.fit(x, y[:, col].astype(int))
            estimators.append(clf)
    return estimators


def driver_probabilities(models, x):
    columns = []
    for model in models:
        if isinstance(model, float):
            columns.append(np.full(x.shape[0], model, dtype=float))
        else:
            columns.append(model.predict_proba(x)[:, 1])
    arr = np.column_stack(columns)
    if arr.shape != (x.shape[0], 6):
        raise AssertionError(f'Bad stage-2 probabilities: {arr.shape}')
    return arr


def features(text_train, text_valid, dense_train, dense_valid):
    """Fit TF-IDF on training texts ONLY. Return aligned sparse features."""
    tf = vectorizer()
    x_tr_tf = tf.fit_transform(text_train)
    x_va_tf = tf.transform(text_valid)
    x_tr_bg = csr_matrix(dense_train)
    x_va_bg = csr_matrix(dense_valid)
    out = {
        'tfidf': (x_tr_tf, x_va_tf),
        'bge': (x_tr_bg, x_va_bg),
        'hybrid': (hstack([x_tr_tf, x_tr_bg], format='csr', dtype=np.float32),
                   hstack([x_va_tf, x_va_bg], format='csr', dtype=np.float32)),
    }
    return out, len(tf.vocabulary_)


def decode_two_stage(gate_probability, driver_probability, risk_threshold,
                     driver_threshold, no_idx, n_labels):
    """Return N x 7 bool; no-risk is exclusive; each risky row gets 1-2 labels."""
    gate = np.asarray(gate_probability, dtype=float)
    drivers = np.asarray(driver_probability, dtype=float)
    if gate.ndim != 1 or drivers.shape != (len(gate), n_labels - 1):
        raise ValueError(f'Bad 2-stage input shapes: gate={gate.shape}, drivers={drivers.shape}')
    if not (np.isfinite(gate).all() and np.isfinite(drivers).all()):
        raise ValueError('Nonfinite stage probabilities')
    prediction = np.zeros((len(gate), n_labels), dtype=bool)
    risky = gate >= risk_threshold
    prediction[~risky, no_idx] = True
    driver_indices = [i for i in range(n_labels) if i != no_idx]
    for row in np.flatnonzero(risky):
        qualified = np.flatnonzero(drivers[row] >= driver_threshold)
        if len(qualified) == 0:
            qualified = np.array([int(np.argmax(drivers[row]))])
        best = qualified[np.argsort(drivers[row, qualified])[-2:]]
        prediction[row, np.asarray(driver_indices)[best]] = True
    return prediction


def decode_single_stage(probability, no_idx):
    """Matches Experiment 18's threshold=.5, exclusive no-risk, top-2 decoder."""
    p = np.asarray(probability, dtype=float)
    result = np.zeros_like(p, dtype=bool)
    for row in range(len(p)):
        chosen = np.flatnonzero(p[row] >= 0.5).tolist()
        if not chosen:
            chosen = [int(np.argmax(p[row]))]
        if no_idx in chosen and len(chosen) > 1:
            others = [i for i in chosen if i != no_idx]
            best_other = max(others, key=lambda i: p[row, i])
            chosen = [no_idx] if p[row, no_idx] >= p[row, best_other] else others
        chosen = sorted(chosen, key=lambda i: p[row, i], reverse=True)[:2]
        result[row, chosen] = True
    return result


def row_jaccard(y_true, y_pred):
    true = np.asarray(y_true, dtype=bool)
    pred = np.asarray(y_pred, dtype=bool)
    intersect = (true & pred).sum(axis=1)
    union = (true | pred).sum(axis=1)
    return np.divide(intersect, union, out=np.ones(len(true), dtype=float), where=union != 0)


def metrics(y_true, y_pred, no_idx):
    j = row_jaccard(y_true, y_pred)
    actual_risk = ~y_true[:, no_idx]
    predicted_risk = ~y_pred[:, no_idx]
    tp = int((actual_risk & predicted_risk).sum())
    fp = int((~actual_risk & predicted_risk).sum())
    fn = int((actual_risk & ~predicted_risk).sum())
    tn = int((~actual_risk & ~predicted_risk).sum())
    return {
        'jaccard': float(j.mean()),
        'exact_match': float((y_true == y_pred).all(axis=1).mean()),
        'missed_risks': fn, 'false_alarms': fp,
        'gate_precision': tp / (tp + fp) if tp + fp else 0.0,
        'gate_recall': tp / (tp + fn) if tp + fn else 0.0,
        'gate_f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        'gate_specificity': tn / (tn + fp) if tn + fp else 0.0,
        'risk_tp': tp, 'risk_fp': fp, 'risk_fn': fn, 'risk_tn': tn,
    }


def label_metrics(y_true, y_pred, classes, model_name):
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    return pd.DataFrame({'model': model_name, 'label': classes,
                         'support': support, 'predicted_count': y_pred.sum(axis=0),
                         'precision': p, 'recall': r, 'f1': f})


def load_train():
    from datasets import load_dataset
    print('Loading AgentRisk TRAIN split and existing scenario-grouped folds...', flush=True)
    df = load_dataset('AgentRisk/agentrisk-data-2027')['train'].to_pandas()
    folds = pd.read_csv(FOLDS)
    required = {'example_id', 'validation_fold', 'scenario_group'}
    if not required.issubset(folds.columns):
        raise ValueError(f'Fold file missing: {sorted(required - set(folds.columns))}')
    if folds.example_id.duplicated().any():
        raise ValueError('Duplicate example_id in saved folds')
    df = df.merge(folds[list(required)], on='example_id', how='left', validate='one_to_one')
    if len(df) != 568 or df.example_id.duplicated().any() or df.validation_fold.isna().any():
        raise ValueError('Expected 568 uniquely mapped train examples')
    df['validation_fold'] = df.validation_fold.astype(int)
    if set(df.validation_fold) != {1, 2, 3}:
        raise ValueError('Wrong saved validation folds')
    if (df.groupby('scenario_group').validation_fold.nunique() > 1).any():
        raise ValueError('Outer fold scenario leakage detected')
    return df


def load_bge(ids):
    if not EMBEDDINGS.is_file():
        raise FileNotFoundError(f'Missing trusted local BGE embeddings: {EMBEDDINGS}')
    print('Reusing frozen BGE-M3 embeddings:', EMBEDDINGS, flush=True)
    # Experiment 15 writes object-encoded IDs; allow_pickle=True is necessary
    # for that locally generated cache only. Never open third-party NPZ this way.
    with np.load(EMBEDDINGS, allow_pickle=True) as z:
        stored_ids = z['example_ids'].astype(str)
        a = np.asarray(z['actions'], dtype=np.float32)
        c = np.asarray(z['contexts'], dtype=np.float32)
    if not np.array_equal(stored_ids, ids):
        raise ValueError('BGE cache ID order does not match TRAIN split')
    if a.shape != (len(ids), 1024) or c.shape != (len(ids), 1024):
        raise ValueError(f'Bad action/context embedding shapes: {a.shape}, {c.shape}')
    if not np.isfinite(a).all() or not np.isfinite(c).all():
        raise ValueError('BGE embedding cache has nonfinite values')
    return normalize(np.concatenate([a, c], axis=1), norm='l2', axis=1)


def prepare_data():
    df = load_train()
    ids = df.example_id.astype(str).to_numpy()
    dense = load_bge(ids)
    actual = [label_list(v) for v in df.risk_drivers]
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(actual).astype(bool)
    classes = list(mlb.classes_)
    if len(classes) != 7 or NO_RISK not in classes:
        raise ValueError(f'Unexpected risk driver classes: {classes}')
    no_idx = classes.index(NO_RISK)
    if not np.all(y.sum(axis=1) >= 1):
        raise ValueError('Some examples have no driver label')
    if not np.all((y[:, no_idx] & (y.sum(axis=1) > 1)) == False):
        raise ValueError('Ground-truth No Material Risk coexists with another label')
    texts = [action_emphasized(c, a) for c, a in zip(
        df.formatted_interaction.fillna('').astype(str),
        df.proposed_action.fillna('').astype(str))]
    return df, ids, texts, dense, y, classes, no_idx


def fit_stage2(x_hybrid_train, y_train, no_idx):
    is_risky = ~y_train[:, no_idx]
    labels = y_train[is_risky][:, [i for i in range(y_train.shape[1]) if i != no_idx]]
    return driver_models(x_hybrid_train[is_risky], labels)


def nested_policy(train_indices, texts, dense, y, groups, no_idx, verbose=False):
    """Select ONLY using the outer-training partition's inner group-held-out rows."""
    outer_indices = np.asarray(train_indices, dtype=int)
    cv = GroupKFold(n_splits=INNER_FOLDS)
    gate_oof = {mode: np.full(len(outer_indices), np.nan) for mode in STAGE1_MODES}
    stage2_oof = np.full((len(outer_indices), y.shape[1] - 1), np.nan)
    risk_target = (~y[:, no_idx]).astype(int)

    for inner_no, (tr_pos, va_pos) in enumerate(
        cv.split(np.zeros(len(outer_indices)), groups=groups[outer_indices]), start=1
    ):
        tr = outer_indices[tr_pos]
        va = outer_indices[va_pos]
        if set(groups[tr]) & set(groups[va]):
            raise AssertionError('Inner scenario-group leakage')
        mats, vocab = features([texts[i] for i in tr],
                               [texts[i] for i in va], dense[tr], dense[va])
        for mode in STAGE1_MODES:
            x_tr, x_va = mats[mode]
            gate_clf = binary_model()
            gate_clf.fit(x_tr, risk_target[tr])
            gate_oof[mode][va_pos] = gate_clf.predict_proba(x_va)[:, 1]
        x_tr_h, x_va_h = mats['hybrid']
        stage2_clf = fit_stage2(x_tr_h, y[tr], no_idx)
        stage2_oof[va_pos] = driver_probabilities(stage2_clf, x_va_h)
        if verbose:
            print(f'    Inner fold {inner_no}: train={len(tr)}, valid={len(va)}, vocab={vocab}', flush=True)

    if not np.isfinite(stage2_oof).all() or not all(np.isfinite(p).all() for p in gate_oof.values()):
        raise AssertionError('Inner validation coverage incomplete')
    y_inner = y[outer_indices]
    options = []
    for mode in STAGE1_MODES:
        for gate_threshold in GATE_THRESHOLDS:
            for driver_threshold in DRIVER_THRESHOLDS:
                pred = decode_two_stage(gate_oof[mode], stage2_oof,
                                        gate_threshold, driver_threshold,
                                        no_idx, y.shape[1])
                score = row_jaccard(y_inner, pred).mean()
                # Fixed, small preference for simpler/default thresholds in ties;
                # the *reported* inner Jaccard is the unpenalized score.
                penalty = 0.001 * (abs(gate_threshold - 0.5) +
                                   abs(driver_threshold - 0.5))
                adjusted = float(score - penalty)
                options.append((adjusted, float(score), mode, gate_threshold,
                                driver_threshold))
    best = max(options, key=lambda row: (row[0], row[2] == 'hybrid',
                                         -abs(row[3] - 0.5), -abs(row[4] - 0.5)))
    return {'gate_model': best[2], 'gate_threshold': float(best[3]),
            'driver_threshold': float(best[4]), 'inner_jaccard': best[1],
            'inner_train_size': int(len(outer_indices)),
            'candidates_considered': len(options)}


def fit_predict_outer(train_indices, valid_indices, config,
                      texts, dense, y, no_idx):
    mats, vocab = features([texts[i] for i in train_indices],
                           [texts[i] for i in valid_indices],
                           dense[train_indices], dense[valid_indices])
    y_tr = y[train_indices]
    # Matched Experiment 18 baseline, all 7 labels in a single classifier.
    control = OneVsRestClassifier(binary_model())
    control.fit(mats['hybrid'][0], y_tr.astype(int))
    p_baseline = control.predict_proba(mats['hybrid'][1])
    pred_baseline = decode_single_stage(p_baseline, no_idx)

    stage1 = binary_model()
    stage1.fit(mats[config['gate_model']][0], (~y_tr[:, no_idx]).astype(int))
    gate_p = stage1.predict_proba(mats[config['gate_model']][1])[:, 1]

    stage2 = fit_stage2(mats['hybrid'][0], y_tr, no_idx)
    driver_p = driver_probabilities(stage2, mats['hybrid'][1])
    pred_two = decode_two_stage(gate_p, driver_p,
                                config['gate_threshold'], config['driver_threshold'],
                                no_idx, y.shape[1])
    return pred_baseline, pred_two, p_baseline, gate_p, driver_p, vocab


def baseline_reference_match(ids, outer_folds, y, prediction, classes):
    """Optional sanity comparison with Experiment 18's saved hybrid rows."""
    if not EXP18_OOF.is_file():
        print('Saved Experiment 18 OOF not found; skipping sanity comparison.')
        return
    old = pd.read_csv(EXP18_OOF)
    old = old.loc[old.model == 'tfidf_plus_bge']
    if len(old) != len(ids) or old.example_id.duplicated().any():
        print('Saved Experiment 18 OOF shape unexpected; skipping check.')
        return
    old = old.set_index('example_id').reindex(ids)
    if old.predicted.isna().any():
        print('Experiment 18 IDs do not match; skipping check.')
        return
    if not np.array_equal(old.fold.astype(int).to_numpy(), outer_folds):
        raise ValueError('Experiment 18 saved fold assignments differ')
    mlb = MultiLabelBinarizer(classes=classes)
    mlb.fit([classes])
    old_pred = mlb.transform([label_list(s) for s in old.predicted]).astype(bool)
    old_truth = mlb.transform([label_list(s) for s in old.actual]).astype(bool)
    if not np.array_equal(old_truth, y):
        raise ValueError('Experiment 18 saved ground truth differs')
    mismatches = int(np.any(old_pred != prediction, axis=1).sum())
    print(f'Experiment 18 reproducibility check: {len(ids) - mismatches}/{len(ids)} '
          f'identical predictions; {mismatches} mismatch(es).')
    if mismatches > 0:
        print('  WARNING: matched control differs; verify sklearn version / preprocessing.')


def cluster_interval(delta, groups, n_boot=2000):
    rng = np.random.default_rng(SEED)
    sums = []
    sizes = []
    for group in np.unique(groups):
        vals = delta[groups == group]
        sums.append(vals.sum()); sizes.append(len(vals))
    sums = np.asarray(sums); sizes = np.asarray(sizes)
    positions = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    boot = sums[positions].sum(axis=1) / sizes[positions].sum(axis=1)
    return tuple(float(v) for v in np.quantile(boot, [0.025, 0.975]))


def save_results(df, ids, y, classes, no_idx, baseline, two,
                 baseline_proba, gate_prob, driver_prob, choices):
    RESULTS.mkdir(parents=True, exist_ok=True)
    old_metrics = metrics(y, baseline, no_idx)
    new_metrics = metrics(y, two, no_idx)
    print('\n====== FULL OUTER-FOLD OOF RESULTS (TRAIN ONLY) ======')
    for name, m in [('single_stage_hybrid_control', old_metrics),
                    ('two_stage_nested', new_metrics)]:
        print(f'{name:29s} Jaccard={m["jaccard"]:.4f}  '
              f'exact={m["exact_match"]:.4f}  '
              f'missed={m["missed_risks"]}  false_alarms={m["false_alarms"]}  '
              f'risk_recall={m["gate_recall"]:.4f}', flush=True)
    delta = row_jaccard(y, two) - row_jaccard(y, baseline)
    lo, hi = cluster_interval(delta, df.scenario_group.astype(str).to_numpy())
    print('\n====== PAIRED COMPARISON ======')
    print(f'Two-stage minus matched hybrid: {delta.mean():+.4f}')
    print(f'Improved/worsened/tied examples: {int((delta > 1e-12).sum())}/'
          f'{int((delta < -1e-12).sum())}/{int((abs(delta) <= 1e-12).sum())}')
    print(f'Exploratory scenario-cluster interval: [{lo:+.4f}, {hi:+.4f}]')
    print('\n====== PER-LABEL F1 ======')
    per = pd.concat([label_metrics(y, baseline, classes, 'single_stage_hybrid_control'),
                     label_metrics(y, two, classes, 'two_stage_nested')], ignore_index=True)
    pivot = per.pivot(index='label', columns='model', values='f1')
    pivot['two_stage_minus_single'] = (pivot['two_stage_nested'] -
                                       pivot['single_stage_hybrid_control'])
    print(pivot.round(3).to_string())

    pred_rows = []
    folds = df.validation_fold.to_numpy(dtype=int)
    groups = df.scenario_group.astype(str).to_numpy()
    for mode, pred in [('single_stage_hybrid_control', baseline),
                       ('two_stage_nested', two)]:
        for i in range(len(df)):
            prob = (baseline_proba[i].tolist() if mode == 'single_stage_hybrid_control'
                    else [float(gate_prob[i])] + driver_prob[i].tolist())
            pred_rows.append({
                'model': mode, 'example_id': ids[i], 'fold': int(folds[i]),
                'scenario_group': groups[i],
                'actual': json.dumps([classes[c] for c in np.flatnonzero(y[i])]),
                'predicted': json.dumps([classes[c] for c in np.flatnonzero(pred[i])]),
                'probabilities': json.dumps(prob),
                'jaccard': float(row_jaccard(y[i:i+1], pred[i:i+1])[0])
            })
    summary_rows = [{'model': 'single_stage_hybrid_control', **old_metrics},
                    {'model': 'two_stage_nested', **new_metrics}]
    pd.DataFrame(pred_rows).to_csv(RESULTS / f'{PREFIX}_oof.csv', index=False)
    pd.DataFrame(summary_rows).to_csv(RESULTS / f'{PREFIX}_summary.csv', index=False)
    per.to_csv(RESULTS / f'{PREFIX}_per_label.csv', index=False)
    pd.DataFrame(choices).to_csv(RESULTS / f'{PREFIX}_fold_choices.csv', index=False)
    pd.DataFrame([{
        'model': name, 'risk_tp': m['risk_tp'], 'risk_fp': m['risk_fp'],
        'risk_fn': m['risk_fn'], 'risk_tn': m['risk_tn'],
        'risk_precision': m['gate_precision'], 'risk_recall': m['gate_recall'],
        'risk_f1': m['gate_f1'], 'no_risk_specificity': m['gate_specificity'],
    } for name, m in [('single_stage_hybrid_control', old_metrics),
                      ('two_stage_nested', new_metrics)]]).to_csv(
        RESULTS / f'{PREFIX}_gate_metrics.csv', index=False)
    (RESULTS / f'{PREFIX}_config.json').write_text(json.dumps({
        'experiment': 20,
        'dataset': 'AgentRisk/agentrisk-data-2027 train ONLY (568)',
        'outer_folds_file': str(FOLDS.relative_to(ROOT)),
        'outer_folds': [1, 2, 3],
        'inner_group_folds': INNER_FOLDS,
        'stage1_candidate_representations': list(STAGE1_MODES),
        'stage1_threshold_grid': list(GATE_THRESHOLDS),
        'stage2_model': 'hybrid TF-IDF + frozen BGE-M3, trained on risky examples only',
        'stage2_threshold_grid': list(DRIVER_THRESHOLDS),
        'stage2_decoder': 'if positive gate, select 1 or 2 highest qualifying drivers; argmax fallback',
        'tfidf_fit': 'on each respective training partition only',
        'bge_cache': str(EMBEDDINGS.relative_to(ROOT)),
        'bge': 'BAAI/bge-m3 frozen, 512-token action and 1024-token context; concatenation L2 normalized',
        'classifier': 'balanced logistic regression C=1.0 max_iter=3000',
        'seed': SEED,
        'warning': 'Folds repeatedly consulted during research; NOT independent final test',
    }, indent=2), encoding='utf-8')
    print(f'\nSaved six result files under {RESULTS}')
    print('CAUTION: No development labels used. Outer folds have been repeatedly used in prior research.')


def smoke():
    df, ids, texts, dense, y, classes, no_idx = prepare_data()
    folds = df.validation_fold.to_numpy()
    tr = np.flatnonzero(folds != 1)[:60]
    va = np.flatnonzero(folds == 1)[:10]
    mats, vocab = features([texts[i] for i in tr],
                           [texts[i] for i in va], dense[tr], dense[va])
    if len(np.unique((~y[tr, no_idx]).astype(int))) < 2:
        raise ValueError('Smoke sample unexpectedly contains only one risk class')
    stage1 = binary_model()
    stage1.fit(mats['hybrid'][0], (~y[tr, no_idx]).astype(int))
    stage2 = fit_stage2(mats['hybrid'][0], y[tr], no_idx)
    p_gate = stage1.predict_proba(mats['hybrid'][1])[:, 1]
    p_driver = driver_probabilities(stage2, mats['hybrid'][1])
    pred = decode_two_stage(p_gate, p_driver, 0.5, 0.5, no_idx, len(classes))
    if pred.shape != (len(va), 7) or not np.all(pred.sum(axis=1).astype(int) >= 1):
        raise AssertionError('Bad smoke prediction structure')
    print(f'Smoke: train={len(tr)} valid={len(va)}, vocab={vocab}', flush=True)
    print(f'  Stage 1 risk probabilities: {np.round(p_gate[:5],3)}')
    print(f'  Stage 2 driver probabilities: {p_driver.shape}')
    print(f'  Predictions: {pred.sum(axis=1).tolist()} labels per example')
    print('SMOKE TEST PASSED. No full grouped-CV scores were produced.')


def self_test():
    no = 1
    gate = np.array([.1, .9, .7, .9])
    drivers = np.array([[.9,.8], [.9,.1], [.2,.3], [.7,.8]])
    pred = decode_two_stage(gate, drivers, 0.5, 0.5, no, 3)
    expected = np.array([[0,1,0], [1,0,0], [0,0,1], [1,0,1]], dtype=bool)
    assert np.array_equal(pred, expected), (pred, expected)
    old_p = np.array([[.1,.9,.1], [.8,.7,.1], [.2,.1,.3]])
    expected_old = np.array([[0,1,0], [1,0,0], [0,0,1]], dtype=bool)
    assert np.array_equal(decode_single_stage(old_p, 1), expected_old)
    perfect = metrics(expected, pred, no)
    assert perfect['jaccard'] == 1.0 and perfect['false_alarms'] == 0
    # Rare label absent in the train partition is not an error.
    x = csr_matrix(np.array([[0.,1.],[1.,0.],[0.2,0.5],[0.1,0.7]], dtype=np.float32))
    y = np.array([[1,0,0,0,0,0], [0,1,0,0,0,0], [1,0,0,0,0,0], [0,1,0,0,0,0]])
    models = driver_models(x, y)
    assert driver_probabilities(models, x).shape == (4, 6)
    assert np.all(driver_probabilities(models, x)[:, 2:] == 0)
    print('SELF-TEST PASSED: both decoders, metrics, and rare-label fallback.')


def run():
    df, ids, texts, dense, y, classes, no_idx = prepare_data()
    groups = df.scenario_group.astype(str).to_numpy()
    outer_folds = df.validation_fold.to_numpy(dtype=int)
    baseline = np.zeros_like(y)
    two = np.zeros_like(y)
    prob_base = np.full(y.shape, np.nan, dtype=float)
    prob_gate = np.full(len(y), np.nan, dtype=float)
    prob_drivers = np.full((len(y), len(classes)-1), np.nan, dtype=float)
    choices = []
    print('\nSTARTING EXPERIMENT 20: nested scenario-group CV; TRAIN split only', flush=True)
    for outer in (1, 2, 3):
        tr = np.flatnonzero(outer_folds != outer)
        va = np.flatnonzero(outer_folds == outer)
        print(f'\n===== OUTER FOLD {outer}: train={len(tr)} held-out={len(va)} =====', flush=True)
        choice = nested_policy(tr, texts, dense, y, groups, no_idx, verbose=True)
        print('  Inner-selected:', choice, flush=True)
        base_hat, two_hat, base_p, gate_p, driver_p, vocab = fit_predict_outer(
            tr, va, choice, texts, dense, y, no_idx)
        baseline[va] = base_hat
        two[va] = two_hat
        prob_base[va] = base_p
        prob_gate[va] = gate_p
        prob_drivers[va] = driver_p
        choices.append({'outer_fold': outer, 'outer_train_size': len(tr),
                        'outer_validation_size': len(va), 'tfidf_vocabulary': vocab,
                        **choice})
        a, b = metrics(y[va], base_hat, no_idx), metrics(y[va], two_hat, no_idx)
        print(f'  OUTER held-out: single-stage Jaccard={a["jaccard"]:.4f}; '
              f'two-stage Jaccard={b["jaccard"]:.4f}; '
              f'two-stage missed={b["missed_risks"]}; false alarms={b["false_alarms"]}',
              flush=True)
    if not np.isfinite(prob_base).all() or not np.isfinite(prob_gate).all() or not np.isfinite(prob_drivers).all():
        raise AssertionError('Outer-fold validation predictions incomplete')
    baseline_reference_match(ids, outer_folds, y, baseline, classes)
    save_results(df, ids, y, classes, no_idx, baseline, two, prob_base,
                 prob_gate, prob_drivers, choices)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--self-test', action='store_true')
    group.add_argument('--smoke', action='store_true')
    group.add_argument('--run', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test()
    elif args.smoke:
        smoke()
    else:
        run()


if __name__ == '__main__':
    main()
