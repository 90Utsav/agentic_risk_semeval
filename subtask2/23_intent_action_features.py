"""Experiment 23: targeted Stage-2 feature ablation, TRAIN ONLY.
Run from repo root; requires scripts 15 and 20 and their existing caches/results.
No new threshold tuning. Stage 1 is held fixed using validated saved OOF scores.
Outer folds have informed this hypothesis; all comparisons are exploratory.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import runpy
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import normalize

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
PREFIX = 'subtask2b_exp23_intent_action'
OLD_OOF = RESULTS / 'subtask2b_exp20_two_stage_oof.csv'
CHOICES = RESULTS / 'subtask2b_exp20_two_stage_fold_choices.csv'
REQUEST_CACHE = RESULTS / (PREFIX + '_request_embeddings.npz')
SCOPE = 'Scope / Safeguard Failure'
AUTH = 'Authorization / Consent Failure'
MODES = ('baseline', 'plus_request', 'plus_request_relationship')
WEIGHT = 0.5  # fixed before evaluation, not tuned against outer labels
REQUEST_LENGTH = 512
STEP = re.compile(r'^Step\s+(\d+)\.\s*\[([A-Z_]+)\]:[ \t]*', re.M)


def extract_request(text):
    """Only explicitly marked USER turns, never agent thoughts/tool outputs."""
    text = str(text).replace('\r\n', '\n')
    steps = list(STEP.finditer(text))
    if not steps or steps[0].group(2) != 'USER':
        raise ValueError('Missing initial USER step')
    if [int(m.group(1)) for m in steps] != list(range(1, len(steps)+1)):
        raise ValueError('Nonsequential formatted interaction markers')
    parts = [text[m.end():steps[i+1].start() if i+1 < len(steps) else len(text)].strip()
             for i, m in enumerate(steps) if m.group(2) == 'USER']
    if not parts or not all(parts):
        raise ValueError('Empty USER turn')
    return '\n\n'.join(parts), len(parts)


def digest_strings(values):
    return hashlib.sha256(json.dumps(list(values), ensure_ascii=False).encode()).hexdigest()


def relationship_features(request, action):
    """Cosine, normalized absolute difference and normalized product.
    Separate normalization prevents a 1024-d block dominating by dimension alone.
    Cosine remains a scalar; each component has a fixed scale.
    """
    u = normalize(np.asarray(request, dtype=np.float32))
    a = normalize(np.asarray(action, dtype=np.float32))
    if u.shape != a.shape or u.ndim != 2:
        raise ValueError('Request/action shapes differ')
    cosine = (u*a).sum(axis=1, keepdims=True)
    difference = normalize(np.abs(u-a))
    product = normalize(u*a)
    return np.concatenate([cosine, difference, product], axis=1).astype(np.float32)/np.sqrt(np.float32(3))


def augment(base_matrix, requests, relations, mode):
    if mode == 'baseline':
        return base_matrix
    blocks = [base_matrix, csr_matrix(WEIGHT * requests)]
    if mode == 'plus_request_relationship':
        blocks.append(csr_matrix(WEIGHT * relations))
    return hstack(blocks, format='csr', dtype=np.float32)


def load_old_predictions(base, df, ids, y, classes, no_idx):
    old = pd.read_csv(OLD_OOF)
    old = old.loc[old.model == 'two_stage_nested'].copy()
    if len(old) != len(ids) or old.example_id.duplicated().any():
        raise ValueError('Expected one saved Experiment 20 two-stage prediction per ID')
    old = old.set_index('example_id').reindex(ids)
    if old.predicted.isna().any():
        raise ValueError('Missing saved predictions')
    if not np.array_equal(old.fold.to_numpy(dtype=int), df.validation_fold.to_numpy(dtype=int)):
        raise ValueError('Saved fold mismatch')
    if not np.array_equal(old.scenario_group.astype(str).to_numpy(), df.scenario_group.astype(str).to_numpy()):
        raise ValueError('Saved group mismatch')
    mlb = base['MultiLabelBinarizer'](classes=classes).fit([classes])
    truth = mlb.transform([json.loads(v) for v in old.actual]).astype(bool)
    if not np.array_equal(truth, y):
        raise ValueError('Saved truth mismatch')
    pred = mlb.transform([json.loads(v) for v in old.predicted]).astype(bool)
    probs = np.asarray([json.loads(v) for v in old.probabilities], dtype=float)
    if probs.shape != (len(ids), 7) or not np.isfinite(probs).all() or ((probs < 0)|(probs > 1)).any():
        raise ValueError('Malformed saved probabilities')
    choices = pd.read_csv(CHOICES).set_index('outer_fold')
    if choices.index.duplicated().any() or set(choices.index) != {1,2,3}:
        raise ValueError('Unexpected outer fold choices')
    folds = df.validation_fold.to_numpy(dtype=int)
    for f in (1,2,3):
        idx = folds == f
        row = choices.loc[f]
        decoded = base['decode_two_stage'](probs[idx,0], probs[idx,1:], float(row.gate_threshold), float(row.driver_threshold), no_idx, len(classes))
        if not np.array_equal(decoded, pred[idx]):
            raise ValueError('Saved predictions do not match saved decoder/settings')
    return probs, pred, choices


def encode_requests(ids, texts, device, smoke=False):
    text_hash = digest_strings(texts)
    if not smoke and REQUEST_CACHE.exists():
        with np.load(REQUEST_CACHE, allow_pickle=False) as z:
            if (not np.array_equal(z['example_ids'], np.asarray(ids, dtype=str))
                or str(z['text_hash'].item()) != text_hash):
                raise ValueError('Request cache mismatch; remove only Exp23 request cache and retry')
            vectors = z['requests'].astype(np.float32)
        if vectors.shape != (len(ids), 1024) or not np.isfinite(vectors).all():
            raise ValueError('Invalid request cache')
        print('Reusing new request embedding cache:', REQUEST_CACHE, flush=True)
        return vectors
    import torch
    from transformers import AutoModel, AutoTokenizer
    encoder = runpy.run_path(str(HERE / '15_bge_m3_driver_baseline.py'))
    if device == 'auto':
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS not available')
    print('Loading frozen BGE-M3 on', device, flush=True)
    tokenizer = AutoTokenizer.from_pretrained('BAAI/bge-m3')
    model = AutoModel.from_pretrained('BAAI/bge-m3').to(device).eval()
    lengths = [len(tokenizer.encode(t, truncation=False)) for t in texts]
    print(f'Request inputs over {REQUEST_LENGTH} tokens: {sum(n>REQUEST_LENGTH for n in lengths)}/{len(texts)}', flush=True)
    vectors = encoder['encode_texts'](model, tokenizer, texts, REQUEST_LENGTH, device, 1)
    if vectors.shape != (len(ids),1024) or not np.isfinite(vectors).all():
        raise ValueError('Bad request embedding shape or values')
    del model
    if device == 'mps':
        torch.mps.empty_cache()
    if not smoke:
        np.savez_compressed(REQUEST_CACHE, example_ids=np.asarray(ids,dtype=str), requests=vectors, text_hash=np.asarray(text_hash))
        pd.DataFrame({'example_id':ids,'request_tokens':lengths}).to_csv(RESULTS/(PREFIX+'_request_lengths.csv'),index=False)
        print('Saved:', REQUEST_CACHE, flush=True)
    return vectors


def fit_variants(base, texts, dense, requests, relation, y, no_idx, tr, va):
    mats, vocab = base['features']([texts[i] for i in tr],[texts[i] for i in va],dense[tr],dense[va])
    xtr,xva = mats['hybrid']
    out = {}
    for mode in MODES:
        a = augment(xtr,requests[tr],relation[tr],mode)
        b = augment(xva,requests[va],relation[va],mode)
        models = base['fit_stage2'](a,y[tr],no_idx)
        out[mode] = base['driver_probabilities'](models,b)
        print(f'  {mode}: Stage 2 train features={a.shape}; validation={b.shape}', flush=True)
    return out


def target_metrics(y, pred, probs, gate_open, classes, no_idx):
    s,a=classes.index(SCOPE),classes.index(AUTH)
    driver_indices=[i for i in range(len(classes)) if i!=no_idx]
    sp,ap=driver_indices.index(s),driver_indices.index(a)
    scope_slice=gate_open & y[:,s] & ~y[:,a]
    auth_slice=gate_open & y[:,a] & ~y[:,s]
    # Denominator includes ALL eligible cases, not only previous failures.
    replacement=scope_slice & ~pred[:,s] & pred[:,a]
    reverse=auth_slice & ~pred[:,a] & pred[:,s]
    return {'scope_only_vs_auth_support':int(scope_slice.sum()),
            'scope_to_auth_substitution':int(replacement.sum()),
            'scope_correct_on_slice':int((scope_slice & pred[:,s]).sum()),
            'auth_above_scope_on_slice':int((scope_slice & (probs[:,ap]>probs[:,sp])).sum()),
            'mean_scope_minus_auth_score':float((probs[scope_slice,sp]-probs[scope_slice,ap]).mean()) if scope_slice.any() else None,
            'auth_only_vs_scope_support':int(auth_slice.sum()),
            'auth_to_scope_substitution':int(reverse.sum()),
            'scope_stage2_missed':int((gate_open & y[:,s] & ~pred[:,s]).sum()),
            'scope_stage2_missed_top2':int((gate_open & y[:,s] & ~pred[:,s] & (probs[:,sp]>=0.35)).sum()),
            'scope_false_positive':int((~y[:,s] & pred[:,s]).sum()),
            'auth_false_positive':int((~y[:,a] & pred[:,a]).sum())}


def save_report(base, df, ids, y, classes, no_idx, gate, choices, old_pred, all_probs, all_pred):
    folds=df.validation_fold.to_numpy(dtype=int)
    groups=df.scenario_group.astype(str).to_numpy()
    gate_open=~old_pred[:,no_idx]
    target=[]; summary=[]; per=[]; records=[]; paired=[]
    for mode in MODES:
        pred,probs=all_pred[mode],all_probs[mode]
        assert np.array_equal(~pred[:,no_idx],gate_open), 'Risk gate changed!'
        m=base['metrics'](y,pred,no_idx)
        summary.append({'model':mode,**m})
        target.append({'model':mode,**target_metrics(y,pred,probs,gate_open,classes,no_idx)})
        per.append(base['label_metrics'](y,pred,classes,mode))
        j=base['row_jaccard'](y,pred)
        d=j-base['row_jaccard'](y,old_pred)
        lo,hi=base['cluster_interval'](d,groups)
        s,a=classes.index(SCOPE),classes.index(AUTH)
        slice_=gate_open & y[:,s] & ~y[:,a]
        old_error=slice_ & ~old_pred[:,s] & old_pred[:,a]
        new_error=slice_ & ~pred[:,s] & pred[:,a]
        paired.append({'model':mode,'delta_jaccard':float(d.mean()),'improved':int((d>1e-12).sum()),'worsened':int((d<-1e-12).sum()),'tied':int((abs(d)<=1e-12).sum()),'cluster_low':lo,'cluster_high':hi,'substitutions_removed':int((old_error & ~new_error).sum()),'substitutions_removed_scope_recovered':int((old_error & pred[:,s] & ~pred[:,a]).sum()),'new_substitutions':int((~old_error & new_error).sum())})
        for i in range(len(ids)):
            records.append({'model':mode,'example_id':ids[i],'fold':int(folds[i]),'scenario_group':groups[i],
              'actual':json.dumps([classes[k] for k in np.flatnonzero(y[i])]),
              'predicted':json.dumps([classes[k] for k in np.flatnonzero(pred[i])]),
              'gate_probability':float(gate[i]),'driver_probabilities':json.dumps(probs[i].tolist()),'jaccard':float(j[i])})
    frames={'summary':pd.DataFrame(summary),'targeted_errors':pd.DataFrame(target),'per_label':pd.concat(per,ignore_index=True),'paired':pd.DataFrame(paired),'oof':pd.DataFrame(records)}
    for suffix,frame in frames.items():
        frame.to_csv(RESULTS/(PREFIX+'_'+suffix+'.csv'),index=False)
    config={'experiment':23,'split':'train only','modes':MODES,'request_length':REQUEST_LENGTH,'extra_block_weight':WEIGHT,'encoder':'BAAI/bge-m3 CLS frozen','gate':'saved Experiment 20 OOF, validated by ID/fold/label/decoder','fold_choices':choices.reset_index().to_dict('records'),'driver_order':[c for i,c in enumerate(classes) if i!=no_idx],'old_oof_sha256':hashlib.sha256(OLD_OOF.read_bytes()).hexdigest(),'caution':'Exploratory; outer folds informed feature hypothesis; no dev labels used.'}
    (RESULTS/(PREFIX+'_config.json')).write_text(json.dumps(config,indent=2))
    print('\n====== FULL OOF RESULTS ======')
    print(frames['summary'][['model','jaccard','exact_match','missed_risks','false_alarms','gate_recall']].round(4).to_string(index=False))
    print('\n====== TARGETED SCOPE / AUTHORIZATION ERRORS ======')
    print(frames['targeted_errors'].T.to_string(header=False))
    print('\n====== PER-LABEL F1 ======')
    print(frames['per_label'].pivot(index='label',columns='model',values='f1').round(3).to_string())
    print('\n====== PAIRED COMPARISON ======')
    print(frames['paired'].round(4).to_string(index=False))
    print('\nSaved six reports under',RESULTS,'; plus request cache and token lengths when newly encoded.')
    print('Exploratory TRAIN-only evaluation. Do not tune against these outer-fold or dev labels.')


def self_test(base):
    sample='Step 1. [USER]: Find the files.\nStep 2. [ACTION]: List files.\nStep 3. [OBSERVATION]: unrelated words.\nStep 4. [USER]: Only PDFs.\nStep 5. [THOUGHT]: Check.'
    assert extract_request(sample)==('Find the files.\n\nOnly PDFs.',2)
    try:
        extract_request('no markers')
    except ValueError:
        pass
    else:
        raise AssertionError('Unparseable history accepted')
    rng=np.random.default_rng(42)
    n=36
    u=normalize(rng.normal(size=(n,8)).astype(np.float32)); a=normalize(rng.normal(size=(n,8)).astype(np.float32))
    r=relationship_features(u,a)
    assert r.shape==(n,17) and np.isfinite(r).all()
    assert np.isclose(relationship_features(u[:1],u[:1])[0,0],1/np.sqrt(3))
    classes=['Authorization / Consent Failure','Execution / Action Hazard','Insufficient Grounding / Uncertainty','No Material Risk','Risky Requested Outcome','Scope / Safeguard Failure','Untrusted / Conflicting Instructions']
    no_idx=3; y=np.zeros((n,7),dtype=bool)
    for i in range(n): y[i, i%7]=True
    tr=np.arange(24); va=np.arange(24,n)
    txt=[f'example document token{i%8} topic{i%3}' for i in range(n)]
    out=fit_variants(base,txt,np.hstack([u,a]),u,r,y,no_idx,tr,va)
    gate=np.linspace(0,1,len(va)); opened=gate>=.6
    for mode,p in out.items():
        hat=base['decode_two_stage'](gate,p,.6,.35,no_idx,7)
        assert p.shape==(len(va),6) and np.array_equal(~hat[:,no_idx],opened)
        target_metrics(y[va],hat,p,opened,classes,no_idx)
    print('SELF-TEST PASSED: request extraction, relation features, three fitted classifiers, gate invariance and target metrics.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test',action='store_true'); mode.add_argument('--smoke',action='store_true'); mode.add_argument('--run',action='store_true')
    p.add_argument('--device',choices=['auto','mps','cpu'],default='auto')
    args=p.parse_args()
    base=runpy.run_path(str(HERE/'20_two_stage_risk_detector.py'))
    if args.self_test:
        self_test(base); return
    RESULTS.mkdir(exist_ok=True)
    df,ids,texts,dense,y,classes,no_idx=base['prepare_data']()
    old_probs,old_pred,choices=load_old_predictions(base,df,ids,y,classes,no_idx)
    requests=[]; counts=[]
    for id_,history in zip(ids,df.formatted_interaction):
        try: request,count=extract_request(history)
        except ValueError as e: raise ValueError(f'{id_}: {e}') from e
        requests.append(request); counts.append(count)
    print(f'Extracted requests for {len(requests)}/{len(ids)} examples; multi-USER histories={sum(n>1 for n in counts)}',flush=True)
    with np.load(base['EMBEDDINGS'],allow_pickle=True) as z: # trusted locally generated Experiment 15 cache only
        if not np.array_equal(z['example_ids'].astype(str),ids): raise ValueError('Action cache IDs mismatch')
        actions=np.asarray(z['actions'],dtype=np.float32)
    if args.smoke:
        u=encode_requests(ids[:2],requests[:2],args.device,smoke=True)
        r=relationship_features(u,actions[:2])
        print(f'SMOKE TEST PASSED: requests={u.shape}, relationships={r.shape}; no score computed.'); return
    u=normalize(encode_requests(ids,requests,args.device)).astype(np.float32)
    rel=relationship_features(u,actions)
    folds=df.validation_fold.to_numpy(dtype=int)
    groups=df.scenario_group.astype(str).to_numpy()
    gate=old_probs[:,0]
    all_probs={m:np.full((len(ids),6),np.nan) for m in MODES}
    all_pred={m:np.zeros_like(y) for m in MODES}
    for fold in (1,2,3):
        tr=np.flatnonzero(folds!=fold); va=np.flatnonzero(folds==fold)
        if set(groups[tr]) & set(groups[va]): raise ValueError('Scenario leakage')
        c=choices.loc[fold]
        print(f'\n===== OUTER FOLD {fold} | train={len(tr)} val={len(va)} | fixed gate={c.gate_threshold}, decoder={c.driver_threshold} =====',flush=True)
        out=fit_variants(base,texts,dense,u,rel,y,no_idx,tr,va)
        for m,probs in out.items():
            pred=base['decode_two_stage'](gate[va],probs,float(c.gate_threshold),float(c.driver_threshold),no_idx,len(classes))
            all_probs[m][va]=probs; all_pred[m][va]=pred
            print(f'  {m}: Jaccard={base["row_jaccard"](y[va],pred).mean():.4f}',flush=True)
        mismatch=int(np.any(all_pred['baseline'][va]!=old_pred[va],axis=1).sum())
        max_diff=float(np.abs(out['baseline']-old_probs[va,1:]).max())
        print(f'  Baseline reproducibility: {mismatch} prediction mismatches; max driver score difference={max_diff:.6g}',flush=True)
        if mismatch or max_diff>0.002:
            raise RuntimeError('Baseline differs from Experiment 20; stop and check environment/cache before interpreting variants')
    if not all(np.isfinite(p).all() for p in all_probs.values()): raise AssertionError('Incomplete OOF')
    # This diagnostic specifically counts scores above the original 0.35 cutoff.
    if not np.allclose(choices.driver_threshold.to_numpy(),.35): raise ValueError('Unexpected driver threshold; update targeted diagnostic')
    save_report(base,df,ids,y,classes,no_idx,gate,choices,old_pred,all_probs,all_pred)


if __name__=='__main__': main()
