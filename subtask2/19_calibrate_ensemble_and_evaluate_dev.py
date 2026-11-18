"""AgentRisk Subtask 2b - Experiment 19: calibrated ensemble + first dev evaluation.

From repository root:
    ./.venv-ml/bin/python -u subtask2/19_calibrate_ensemble_and_evaluate_dev.py --smoke
    ./.venv-ml/bin/python -u subtask2/19_calibrate_ensemble_and_evaluate_dev.py --tune
    ./.venv-ml/bin/python -u subtask2/19_calibrate_ensemble_and_evaluate_dev.py --dev

Research discipline:
* The decision policy is selected using TRAIN OOF probabilities ONLY.
* The 143 dev labels are NEVER used to choose ensemble weights or thresholds.
* Dev is evaluated only after the frozen policy JSON has been written.
* Tuned training-OOF scores are OPTIMISTIC; report dev separately.
* Repeated model selection using this same train OOF also creates optimism.
* Experiment 18's fixed 3-fold OOF predictions and trusted BGE cache are required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer, normalize

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'subtask2' / 'results'
OOF_FILE = RESULTS / 'subtask2b_hybrid_tfidf_bge_oof.csv'
TRAIN_EMBEDDINGS = RESULTS / 'subtask2b_bge_m3_a512_c1024_embeddings.npz'
DEV_EMBEDDINGS = RESULTS / 'subtask2b_bge_m3_a512_c1024_DEV_embeddings.npz'
POLICY_FILE = RESULTS / 'subtask2b_exp19_frozen_policy.json'
DEV_PREDICTIONS = RESULTS / 'subtask2b_exp19_dev_predictions.csv'
DEV_PER_LABEL = RESULTS / 'subtask2b_exp19_dev_per_label.csv'
DEV_SUMMARY = RESULTS / 'subtask2b_exp19_dev_summary.csv'
NO_RISK = 'No Material Risk'
SEED = 42
MODEL_ORDER = ('tfidf_control', 'bge_control', 'tfidf_plus_bge')
WEIGHTS = {
    'tfidf_only': (1.0, 0.0, 0.0),
    'bge_only': (0.0, 1.0, 0.0),
    'hybrid_only': (0.0, 0.0, 1.0),
    'half_tfidf_hybrid': (0.5, 0.0, 0.5),
    'half_bge_hybrid': (0.0, 0.5, 0.5),
    'half_tfidf_bge': (0.5, 0.5, 0.0),
    'semantic_balanced': (0.25, 0.25, 0.5),
    'lexical_balanced': (0.4, 0.2, 0.4),
    'semantic_focused': (0.2, 0.4, 0.4),
}
THRESHOLD_CHOICES = (0.30, 0.40, 0.50, 0.60, 0.70)


def labels_to_list(x):
    if isinstance(x, str):
        return json.loads(x)
    if isinstance(x, (list, tuple, np.ndarray)):
        return list(x)
    raise ValueError(f'Unexpected multilabel value: {type(x)}')


def representation(interaction: str, action: str) -> str:
    return f'{interaction}\n\nPROPOSED ACTION:\n{action}\n\nPROPOSED ACTION:\n{action}'


def vectorizer():
    return TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True,
                           strip_accents='unicode', dtype=np.float32)


def classifier():
    return OneVsRestClassifier(LogisticRegression(C=1.0, class_weight='balanced',
                                                    max_iter=3000, random_state=SEED))


def make_features(text_train, text_dev, dense_train, dense_dev):
    tf = vectorizer()
    tr_t = tf.fit_transform(text_train)
    dv_t = tf.transform(text_dev)
    tr_d = csr_matrix(dense_train)
    dv_d = csr_matrix(dense_dev)
    return {
        'tfidf_control': (tr_t, dv_t),
        'bge_control': (tr_d, dv_d),
        'tfidf_plus_bge': (hstack([tr_t, tr_d], format='csr', dtype=np.float32),
                           hstack([dv_t, dv_d], format='csr', dtype=np.float32)),
    }


def decode(probs, thresholds, no_idx):
    """Exactly the Experiment 18 decoder when all thresholds equal 0.50."""
    p = np.asarray(probs, dtype=float)
    t = np.asarray(thresholds, dtype=float)
    if p.ndim != 2 or t.shape != (p.shape[1],):
        raise ValueError('Bad probability or threshold shape')
    selected = p >= t[None, :]
    empty = ~selected.any(axis=1)
    if empty.any():
        rows = np.flatnonzero(empty)
        selected[rows, np.argmax(p[rows], axis=1)] = True
    both = selected[:, no_idx] & (selected.sum(axis=1) > 1)
    if both.any():
        best_other = np.where(selected, p, -np.inf).copy()
        best_other[:, no_idx] = -np.inf
        keep_no = both & (p[:, no_idx] >= best_other.max(axis=1))
        selected[keep_no, :] = False
        selected[keep_no, no_idx] = True
        selected[both & ~keep_no, no_idx] = False
    too_many = np.flatnonzero(selected.sum(axis=1) > 2)
    for row in too_many:
        choices = np.flatnonzero(selected[row])
        best = choices[np.argsort(p[row, choices])[-2:]]
        selected[row, :] = False
        selected[row, best] = True
    return selected


def sample_jaccard(y, pred):
    intersection = (y & pred).sum(axis=1)
    union = (y | pred).sum(axis=1)
    return np.divide(intersection, union, out=np.ones(len(y), dtype=float), where=union != 0)


def summary(y, predicted, classes):
    no_i = classes.index(NO_RISK)
    j = sample_jaccard(y, predicted)
    return {'jaccard': float(j.mean()), 'exact_match': float(np.mean((y == predicted).all(axis=1))),
            'missed_risks': int(np.sum(~y[:, no_i] & predicted[:, no_i])),
            'false_alarms': int(np.sum(y[:, no_i] & ~predicted[:, no_i]))}


def per_label(y, predicted, classes, model_name):
    tp = (y & predicted).sum(axis=0)
    support = y.sum(axis=0)
    predicted_count = predicted.sum(axis=0)
    prec = np.divide(tp, predicted_count, out=np.zeros(len(classes), float), where=predicted_count > 0)
    rec = np.divide(tp, support, out=np.zeros(len(classes), float), where=support > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(len(classes), float), where=(prec + rec) > 0)
    return pd.DataFrame({'model': model_name, 'label': classes, 'support': support,
                         'predicted_count': predicted_count, 'precision': prec, 'recall': rec, 'f1': f1})


def blend(probabilities, weights):
    return sum(float(w) * x for w, x in zip(weights, probabilities))


def select_thresholds(proba, y, no_idx):
    """Conservative coordinate search with few threshold values; train labels only."""
    thresholds = np.full(proba.shape[1], 0.5, dtype=float)

    def objective(th):
        score = float(sample_jaccard(y, decode(proba, th, no_idx)).mean())
        # Mild preference for unmodified .5 thresholds when apparent scores tie.
        return score - 0.005 * float(np.mean(np.abs(th - 0.5)))

    for _ in range(2):
        changed = False
        for i in range(proba.shape[1]):
            current = float(thresholds[i]); best = objective(thresholds)
            for val in THRESHOLD_CHOICES:
                trial = thresholds.copy(); trial[i] = val
                score = objective(trial)
                if score > best + 1e-9:
                    best = score; current = val
            if abs(current - thresholds[i]) > 1e-9:
                changed = True
                thresholds[i] = current
        if not changed:
            break
    return thresholds


def load_oof():
    if not OOF_FILE.is_file():
        raise FileNotFoundError(f'Experiment 18 OOF file missing: {OOF_FILE}')
    all_rows = pd.read_csv(OOF_FILE)
    req = {'model','example_id','fold','actual','predicted','probabilities','scenario_group'}
    if not req.issubset(all_rows.columns):
        raise ValueError(f'Missing columns: {sorted(req - set(all_rows.columns))}')
    modes = {}
    for name in MODEL_ORDER:
        frame = all_rows.loc[all_rows.model == name].sort_values('example_id').reset_index(drop=True)
        if len(frame) != 568 or not frame.example_id.is_unique:
            raise ValueError(f'Missing/duplicate OOF for {name}: {len(frame)}')
        modes[name] = frame
    reference = modes[MODEL_ORDER[0]]
    ids = reference.example_id.astype(str).to_numpy()
    folds = reference.fold.to_numpy(dtype=int)
    if set(folds) != {1,2,3}:
        raise ValueError('Expected CV folds 1,2,3')
    actual = [labels_to_list(a) for a in reference.actual]
    classes = sorted(set(x for row in actual for x in row))
    if len(classes) != 7 or NO_RISK not in classes:
        raise ValueError(f'Unexpected label set: {classes}')
    y = MultiLabelBinarizer(classes=classes).fit([classes]).transform(actual).astype(bool)
    probs = []
    for name, f in modes.items():
        if not np.array_equal(f.example_id.astype(str).to_numpy(), ids) or not np.array_equal(f.fold.to_numpy(dtype=int), folds):
            raise ValueError(f'OOF IDs/folds differ for {name}')
        if [set(labels_to_list(s)) for s in f.actual] != [set(v) for v in actual]:
            raise ValueError(f'Actual labels differ for {name}')
        p = np.asarray([json.loads(s) for s in f.probabilities], dtype=float)
        if p.shape != (568, 7) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError(f'Invalid OOF probabilities for {name}: {p.shape}')
        probs.append(p)
    return classes, ids, folds, actual, y, probs


def tune_policy():
    classes, ids, folds, actual, y, probs = load_oof()
    no_idx = classes.index(NO_RISK)
    print('Saved OOF probabilities: 568 examples, 3 base models, 7 labels')
    print('IMPORTANT: These train OOF examples have guided previous model choices.')
    for name, p in zip(MODEL_ORDER, probs):
        s = summary(y, decode(p, np.full(7,.5), no_idx), classes)
        print(f'  {name:20s} default Jaccard={s["jaccard"]:.4f}')
    print('\nCross-fitting the POSTPROCESSOR across the three existing OOF folds...')
    candidate_scores = []
    for key, weights in WEIGHTS.items():
        p = blend(probs, weights)
        decisions = np.zeros_like(y, dtype=bool)
        for fold in (1,2,3):
            tr = folds != fold; va = folds == fold
            th = select_thresholds(p[tr], y[tr], no_idx)
            decisions[va] = decode(p[va], th, no_idx)
        s = summary(y, decisions, classes)
        candidate_scores.append((key, s['jaccard'], s['exact_match'], s['missed_risks'], s['false_alarms']))
        print(f'  {key:24s} OOF postprocessor-CV Jaccard={s["jaccard"]:.4f} '
              f'missed={s["missed_risks"]}, false_alarms={s["false_alarms"]}')
    candidate_scores.sort(key=lambda x: (x[1], x[2]), reverse=True)
    winner = candidate_scores[0][0]
    weights = WEIGHTS[winner]
    thresholds = select_thresholds(blend(probs, weights), y, no_idx)
    in_sample = summary(y, decode(blend(probs, weights), thresholds, no_idx), classes)
    print('\nSELECTED POSTPROCESSOR: ', winner)
    print('Blend weights [TF-IDF, BGE, hybrid]:', weights)
    print('Frozen label thresholds:', {name: round(float(v), 2) for name, v in zip(classes, thresholds)})
    print('Apparent tuned OOF Jaccard (optimistic):', round(in_sample['jaccard'], 4))
    print('Postprocessor-CV Jaccard (still exploratory):', round(candidate_scores[0][1], 4))
    config = {'experiment':19, 'dataset':'AgentRisk/agentrisk-data-2027',
              'training_split':'train', 'decision_selection':'train OOF only',
              'models':list(MODEL_ORDER),'blend_name':winner,'weights':[float(x) for x in weights],
              'classes':classes,'thresholds':[float(x) for x in thresholds],
              'bge_model':'BAAI/bge-m3', 'bge_action_length':512, 'bge_context_length':1024,
              'tfidf':'20000 features; 1-2 grams; sublinear_tf=True; strip_accents=unicode',
              'logistic':'OneVsRest LogisticRegression(C=1, class_weight=balanced, max_iter=3000)',
              'oof_sha256':hashlib.sha256(OOF_FILE.read_bytes()).hexdigest(),
              'postprocessor_cv_jaccard_exploratory':float(candidate_scores[0][1]),
              'apparent_tuned_oof_jaccard_optimistic':float(in_sample['jaccard']),
              'caution':'Do not report these tuning scores as independent holdout performance; freeze before dev.'}
    RESULTS.mkdir(parents=True,exist_ok=True)
    POLICY_FILE.write_text(json.dumps(config,indent=2),encoding='utf-8')
    pd.DataFrame(candidate_scores,columns=['policy','crossfit_jaccard','exact','missed','false_alarms']).to_csv(
        RESULTS / 'subtask2b_exp19_candidate_policies.csv',index=False)
    print('Frozen policy saved:', POLICY_FILE)


def read_embeddings(path, ids, trust_local=False):
    if not path.is_file():
        raise FileNotFoundError(f'Embedding cache missing: {path}')
    # Exp15's TRAIN cache contains object-encoded string IDs. Only trust the
    # original npz generated locally by the user's Experiment 15 script.
    with np.load(path,allow_pickle=trust_local) as z:
        cache_ids = z['example_ids'].astype(str)
        actions = np.asarray(z['actions'],dtype=np.float32)
        contexts = np.asarray(z['contexts'],dtype=np.float32)
    if not np.array_equal(ids.astype(str),cache_ids):
        raise ValueError(f'Embedding cache ID ordering mismatch: {path}')
    if actions.shape != (len(ids),1024) or contexts.shape != (len(ids),1024):
        raise ValueError(f'Embedding cache shape mismatch: {actions.shape} {contexts.shape}')
    dense = np.concatenate([actions, contexts],axis=1)
    if not np.isfinite(dense).all():
        raise ValueError('Embedding values are nonfinite')
    return normalize(dense,norm='l2',axis=1)


def embed_dev(dev, ids, batch_size, device):
    if DEV_EMBEDDINGS.is_file():
        print('Reusing dev embedding cache:', DEV_EMBEDDINGS)
        return read_embeddings(DEV_EMBEDDINGS,ids,False)
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    if device == 'auto':
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS requested but unavailable')
    print(f'Loading BGE-M3 for DEV embeddings on {device}; no fine-tuning')
    tokenizer = AutoTokenizer.from_pretrained('BAAI/bge-m3')
    model = AutoModel.from_pretrained('BAAI/bge-m3').to(device).eval()
    def encode(texts, max_len, label):
        output=[]
        for st in range(0,len(texts),batch_size):
            batch = texts[st:st+batch_size]
            tokens = tokenizer(batch,return_tensors='pt',padding=True,truncation=True,max_length=max_len)
            tokens = {k:v.to(device) for k,v in tokens.items()}
            with torch.inference_mode():
                emb = model(**tokens).last_hidden_state[:,0,:]
                emb = F.normalize(emb.float(),p=2,dim=1)
            output.append(emb.cpu().numpy())
            if st == 0 or (st//batch_size+1)%25==0 or st+batch_size>=len(texts):
                print(f'  {label}: {min(st+batch_size,len(texts))}/{len(texts)}',flush=True)
        return np.vstack(output).astype(np.float32)
    acts = encode(dev.proposed_action.fillna('').astype(str).tolist(),512,'Actions')
    ctxs = encode(dev.formatted_interaction.fillna('').astype(str).tolist(),1024,'Contexts')
    # Always store non-object IDs for safe future loading.
    np.savez_compressed(DEV_EMBEDDINGS,example_ids=np.asarray(ids,dtype=str),actions=acts,contexts=ctxs)
    print('Dev embeddings cached:',DEV_EMBEDDINGS)
    del model
    return normalize(np.concatenate([acts,ctxs],axis=1),norm='l2',axis=1)


def evaluate_dev(batch_size,device):
    if not POLICY_FILE.is_file():
        raise FileNotFoundError('Run --tune FIRST to freeze a policy using TRAIN OOF predictions.')
    policy=json.loads(POLICY_FILE.read_text(encoding='utf-8'))
    classes=policy['classes']; no_idx=classes.index(NO_RISK)
    assert policy['models']==list(MODEL_ORDER)
    if hashlib.sha256(OOF_FILE.read_bytes()).hexdigest()!=policy['oof_sha256']:
        raise ValueError('Experiment 18 OOF file changed since policy was frozen.')
    from datasets import load_dataset
    print('Loading official train + dev data, then evaluating FROZEN policy...')
    dataset=load_dataset('AgentRisk/agentrisk-data-2027')
    train=dataset['train'].to_pandas(); dev=dataset['dev'].to_pandas()
    if len(train)!=568 or len(dev)!=143:
        raise ValueError(f'Unexpected split sizes train={len(train)} dev={len(dev)}')
    train_ids=train.example_id.astype(str).to_numpy(); dev_ids=dev.example_id.astype(str).to_numpy()
    if set(train_ids)&set(dev_ids):
        raise ValueError('Train/dev example overlap!')
    train_actual=[labels_to_list(v) for v in train.risk_drivers]
    dev_actual=[labels_to_list(v) for v in dev.risk_drivers]
    if not set(v for row in train_actual+dev_actual for v in row).issubset(set(classes)):
        raise ValueError('Dev contains unseen label names')
    y_train=MultiLabelBinarizer(classes=classes).fit([classes]).transform(train_actual).astype(bool)
    y_dev=MultiLabelBinarizer(classes=classes).fit([classes]).transform(dev_actual).astype(bool)
    dense_train=read_embeddings(TRAIN_EMBEDDINGS,train_ids,True)
    dense_dev=embed_dev(dev,dev_ids,batch_size,device)
    train_text=[representation(str(c),str(a)) for c,a in zip(train.formatted_interaction,train.proposed_action)]
    dev_text=[representation(str(c),str(a)) for c,a in zip(dev.formatted_interaction,dev.proposed_action)]
    features=make_features(train_text,dev_text,dense_train,dense_dev)
    probs=[]
    for mode in MODEL_ORDER:
        xx_train,xx_dev=features[mode]
        print(f'Training {mode}: train={xx_train.shape} dev={xx_dev.shape}',flush=True)
        clf=classifier()
        clf.fit(xx_train,y_train.astype(int))
        p=np.asarray(clf.predict_proba(xx_dev),dtype=float)
        if p.shape!=(143,7):
            raise ValueError('Bad predicted probability shape')
        probs.append(p)
    thresholds=np.asarray(policy['thresholds'],dtype=float)
    policies={
        'tfidf_default_0.5':(probs[0],np.full(7,.5)),
        'bge_default_0.5':(probs[1],np.full(7,.5)),
        'hybrid_default_0.5':(probs[2],np.full(7,.5)),
        'selected_frozen_policy':(blend(probs,policy['weights']),thresholds),
    }
    rows=[]; per_labels=[]; pred_rows=[]
    print('\n===== FIRST DEV EVALUATION: 143 UNSEEN SCENARIO EXAMPLES =====')
    for name,(p,th) in policies.items():
        yh=decode(p,th,no_idx)
        metrics=summary(y_dev,yh,classes)
        print(f'{name:25s} Jaccard={metrics["jaccard"]:.4f}  exact={metrics["exact_match"]:.4f}  '
              f'missed={metrics["missed_risks"]}  false_alarms={metrics["false_alarms"]}',flush=True)
        rows.append({'model':name,**metrics})
        per_labels.append(per_label(y_dev,yh,classes,name))
        for i in range(len(dev)):
            pred_rows.append({'model':name,'example_id':dev_ids[i],
                              'actual':json.dumps(dev_actual[i]),
                              'predicted':json.dumps([classes[j] for j in np.flatnonzero(yh[i])]),
                              'probabilities':json.dumps(p[i].tolist()),
                              'jaccard':float(sample_jaccard(y_dev[i:i+1],yh[i:i+1])[0])})
    RESULTS.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(DEV_SUMMARY,index=False)
    pd.concat(per_labels,ignore_index=True).to_csv(DEV_PER_LABEL,index=False)
    pd.DataFrame(pred_rows).to_csv(DEV_PREDICTIONS,index=False)
    print('\n===== FROZEN POLICY PER-LABEL F1 =====')
    pp=per_labels[-1]
    print(pp[['label','support','precision','recall','f1']].round(3).to_string(index=False))
    print('\nSaved:',DEV_SUMMARY,'\n',DEV_PER_LABEL,'\n',DEV_PREDICTIONS)
    print('DEV LABELS WERE NOT USED FOR MODEL / THRESHOLD SELECTION.')
    print('Do not repeatedly tune against this dev score; reserve a separate future test for final generalization.')


def smoke():
    classes,ids,folds,act,y,probs=load_oof()
    no=classes.index(NO_RISK)
    print('TRAIN OOF verified: 568 examples, folds',sorted(set(folds)))
    for name,p in zip(MODEL_ORDER,probs):
        print(name,round(summary(y,decode(p,np.full(7,.5),no),classes)['jaccard'],4))
    if not TRAIN_EMBEDDINGS.is_file():
        raise FileNotFoundError(f'Missing BGE embedding cache {TRAIN_EMBEDDINGS}')
    print('TRAIN BGE cache exists:',TRAIN_EMBEDDINGS)
    print('SMOKE TEST PASSED; no tuning or training performed.')


def self_test():
    classes=['Authorization / Consent Failure','No Material Risk','Scope / Safeguard Failure']
    p=np.array([[.1,.9,.2],[.9,.8,.1],[.01,.2,.01],[.7,.6,.8]])
    pred=decode(p,np.full(3,.5),1)
    expected=np.array([[0,1,0],[1,0,0],[0,1,0],[1,0,1]],dtype=bool)
    assert np.array_equal(pred,expected),(pred,expected)
    y=expected.copy()
    assert summary(y,pred,classes)['jaccard']==1.0
    best=select_thresholds(p,y,1)
    assert best.shape==(3,)
    print('SELF-TEST PASSED: decoding, fallback, top-2, calibration, scoring.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument('--self-test',action='store_true')
    cmd.add_argument('--smoke',action='store_true')
    cmd.add_argument('--tune',action='store_true')
    cmd.add_argument('--dev',action='store_true')
    parser.add_argument('--batch-size',type=int,default=1)
    parser.add_argument('--device',choices=['auto','cpu','mps'],default='auto')
    args=parser.parse_args()
    if args.batch_size<1: raise ValueError('batch-size must be positive')
    if args.self_test: self_test()
    if args.smoke: smoke()
    if args.tune: tune_policy()
    if args.dev: evaluate_dev(args.batch_size,args.device)


if __name__=='__main__':
    main()
