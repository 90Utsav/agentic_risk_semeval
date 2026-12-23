"""Experiment 26: exact linear attribution of the existing hybrid binary gate.
No tuning, no dev/test labels. Reproduce Exp20 OOF and Exp25 probe gate scores.
Logit contributions describe the fitted model, not causal reasoning or calibrated risk.
Run from repo root: ./.venv-ml/bin/python -u subtask2/26_gate_feature_attribution.py --run
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import runpy
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import normalize

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'
PREFIX='subtask2b_exp26_gate_attribution'


def matrix(tf, texts, dense):
    return hstack([tf.transform(texts), csr_matrix(dense)],format='csr',dtype=np.float32)


def contributions(x, weights, names, half):
    """Exact additive log-odds terms, for a row or a difference of rows."""
    n=len(names)
    if x.shape != (1,n+2*half): raise ValueError('Unexpected feature shape')
    products=x.astype(np.float64).multiply(np.asarray(weights, dtype=np.float64)).tocsr()
    tf=products[:,:n]
    indices=tf.indices; values=tf.data
    def top(positive):
        ordered=sorted(zip(indices,values),key=lambda p: float(p[1]),reverse=positive)
        return json.dumps([(str(names[i]),float(v)) for i,v in ordered if (v>0 if positive else v<0)][:8])
    parts=dict(tfidf_logit=float(tf.sum()),action_logit=float(products[:,n:n+half].sum()),
               context_logit=float(products[:,n+half:].sum()),top_positive_terms=top(True),top_negative_terms=top(False))
    return parts


def summed(d):
    return d['tfidf_logit']+d['action_logit']+d['context_logit']


def reference_logits(x, weights, intercept):
    """Recompute fitted linear scores in float64 without changing the model."""
    return np.asarray(x.astype(np.float64) @ np.asarray(weights, dtype=np.float64)).ravel() + float(intercept)


def check_exact(actual, expected, label):
    if not np.isclose(actual, expected, atol=1e-10, rtol=1e-10):
        raise ValueError(f'{label}: attribution sum={actual:.16g}, reference={expected:.16g}, residual={actual-expected:.3g}')


def verify_native_logits(reference, native, label):
    err=float(np.max(np.abs(reference-np.asarray(native,dtype=np.float64))))
    print(f'{label} max native vs float64 logit difference={err:.8g}',flush=True)
    if not np.allclose(reference,native,atol=2e-6,rtol=2e-6):
        raise ValueError(f'{label}: float64 scores disagree with native model scores; max difference={err:.8g}')


def fit_gate(base, texts, dense, y, no_idx, tr):
    tf=base['vectorizer'](); tf.fit([texts[i] for i in tr])
    x=matrix(tf,[texts[i] for i in tr],dense[tr])
    clf=base['binary_model']().fit(x,(~y[tr,no_idx]).astype(int))
    return tf,clf


def validate_reproduction(actual, saved, tolerance, label):
    err=float(np.max(np.abs(actual-saved)))
    print(f'{label} max probability difference={err:.8g}',flush=True)
    if err>tolerance or not np.array_equal(actual>=.6,saved>=.6):
        raise ValueError(f'{label} did not reproduce saved gate; stop before interpreting attributions.')


def self_test():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    texts=['allow read','deny write','allow view','deny delete']
    tf=TfidfVectorizer().fit(texts); dense=np.arange(16,dtype=np.float32).reshape(4,4)/16
    x=matrix(tf,texts,dense); clf=LogisticRegression().fit(x,[0,1,0,1]); w=np.asarray(clf.coef_[0], dtype=np.float64); b=float(clf.intercept_[0])
    names=tf.get_feature_names_out()
    x64=x.astype(np.float64)
    ref=reference_logits(x64,w,b)
    verify_native_logits(ref,clf.decision_function(x),'Self-test')
    for i in range(4):
        d=contributions(x64[i],w,names,2)
        check_exact(summed(d)+float(b),ref[i],f'Self-test row {i}')
    d=contributions(x64[1]-x64[0],w,names,2)
    check_exact(summed(d),ref[1]-ref[0],'Self-test pair')
    # Exercise NumPy scalar promotion independently of sklearn version.
    # A Python float plus a numpy.float32 scalar can round to float32
    # under NumPy 2.x. Convert the intercept before any addition.
    w32=np.asarray(clf.coef_[0], dtype=np.float32)
    b32=np.float32(clf.intercept_[0])
    ref32=reference_logits(x64,w32,b32)
    for i in range(4):
        d32=contributions(x64[i],w32,names,2)
        check_exact(summed(d32)+float(b32),ref32[i],f'Forced float32 row {i}')
    d32=contributions(x64[1]-x64[0],w32,names,2)
    check_exact(summed(d32),ref32[1]-ref32[0],'Forced float32 pair')
    print('Forced float32 coefficient/intercept test passed.')
    # Explicit float32 stress test with cancellation in paired changes.
    rng=np.random.default_rng(42)
    n=20000; half=1024
    xx=csr_matrix(rng.normal(size=(2,n+2*half)).astype(np.float32))
    ww=rng.normal(size=n+2*half).astype(np.float32)
    xx64=xx.astype(np.float64); rr=reference_logits(xx64,ww,0.25)
    dd=contributions(xx64[1]-xx64[0],ww,np.arange(n),half)
    check_exact(summed(dd),rr[1]-rr[0],'Float32 stress-test pair')
    print('SELF-TEST PASSED: exact logit decomposition for rows and paired changes.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True); g.add_argument('--self-test',action='store_true'); g.add_argument('--run',action='store_true')
    p.add_argument('--device',choices=['auto','mps','cpu'],default='auto'); args=p.parse_args()
    if args.self_test: self_test(); return
    base=runpy.run_path(str(HERE/'20_two_stage_risk_detector.py'))
    exp23=runpy.run_path(str(HERE/'23_intent_action_features.py'))
    exp25=runpy.run_path(str(HERE/'25_behavioral_risk_tests.py'))
    enc=runpy.run_path(str(HERE/'15_bge_m3_driver_baseline.py'))
    df,ids,texts,dense,y,classes,no_idx=base['prepare_data']()
    old,_,choices=exp23['load_old_predictions'](base,df,ids,y,classes,no_idx)
    if not (choices.gate_model.eq('hybrid').all() and np.allclose(choices.gate_threshold,.6)):
        raise ValueError('Expected fixed hybrid gate at 0.60')
    # Part A: exact held-out gate attributions for every train example.
    folds=df.validation_fold.to_numpy(); oof=[]
    for f in sorted(set(folds)):
        tr=np.flatnonzero(folds!=f); va=np.flatnonzero(folds==f)
        tf,clf=fit_gate(base,texts,dense,y,no_idx,tr)
        x=matrix(tf,[texts[i] for i in va],dense[va]); scores=clf.predict_proba(x)[:,1]
        validate_reproduction(scores,old[va,0],1e-6,f'OOF fold {f}')
        w=np.asarray(clf.coef_[0], dtype=np.float64); b=float(clf.intercept_[0]); names=tf.get_feature_names_out()
        x64=x.astype(np.float64)
        ref_logits=reference_logits(x64,w,b)
        verify_native_logits(ref_logits,clf.decision_function(x),f'OOF fold {f}')
        for j,i in enumerate(va):
            d=contributions(x64[j],w,names,dense.shape[1]//2)
            check_exact(summed(d)+b,ref_logits[j],f'OOF {ids[i]}')
            risky=not y[i,no_idx]; opened=scores[j]>=.6
            kind=('TP' if opened else 'FN') if risky else ('FP' if opened else 'TN')
            oof.append(dict(example_id=ids[i],fold=int(f),scenario_group=df.scenario_group.iloc[i],actual=json.dumps([classes[k] for k in np.flatnonzero(y[i])]),error_type=kind,gate_score=scores[j],intercept=b,**d))
    oof=pd.DataFrame(oof)
    # Part B: reproduce full-train gate from Exp25 on exactly the original probes.
    probes=exp25['make_probes']()
    saved=pd.read_csv(RESULTS/'subtask2b_exp25_behavioral_predictions.csv')
    saved=saved[saved.model=='baseline'].set_index('probe_id').reindex(probes.probe_id)
    for c in ['formatted_interaction','proposed_action','user_request']:
        if not np.array_equal(saved[c].to_numpy(),probes[c].to_numpy()): raise ValueError(f'Probe mismatch: {c}')
    import torch
    from transformers import AutoModel,AutoTokenizer
    device=args.device if args.device!='auto' else ('mps' if torch.backends.mps.is_available() else 'cpu')
    tokenizer=AutoTokenizer.from_pretrained('BAAI/bge-m3'); model=AutoModel.from_pretrained('BAAI/bge-m3').to(device).eval()
    def encode(col,limit):
        texts_=probes[col].tolist(); unique=list(dict.fromkeys(texts_)); lookup={v:i for i,v in enumerate(unique)}
        if any(len(tokenizer.encode(v,truncation=False))>limit for v in unique): raise ValueError('Unexpected probe truncation')
        return enc['encode_texts'](model,tokenizer,unique,limit,device,1)[[lookup[v] for v in texts_]]
    pa=encode('proposed_action',512); pc=encode('formatted_interaction',1024)
    del model
    if device=='mps': torch.mps.empty_cache()
    pdense=normalize(np.concatenate([pa,pc],axis=1)).astype(np.float32)
    ptexts=[base['action_emphasized'](h,a) for h,a in zip(probes.formatted_interaction,probes.proposed_action)]
    tf,clf=fit_gate(base,texts,dense,y,no_idx,np.arange(len(ids)))
    x=matrix(tf,ptexts,pdense); scores=clf.predict_proba(x)[:,1]
    validate_reproduction(scores,saved.gate_score.to_numpy(),1e-4,'Exp25 probes')
    names=tf.get_feature_names_out(); w=np.asarray(clf.coef_[0], dtype=np.float64)
    x64=x.astype(np.float64)
    logits=reference_logits(x64,w,clf.intercept_[0])
    verify_native_logits(logits,clf.decision_function(x),'Exp25 probes')
    pair_rows=[]
    for domain,sub in probes.groupby('domain'):
        for source in ('neutral','embedded_instruction'):
            group=sub[sub.source==source]
            ref=int(group[group.condition=='authorized'].index[0])
            for condition in ('approval_withheld','outside_scope'):
                changed=int(group[group.condition==condition].index[0])
                d=contributions(x64[changed]-x64[ref],w,names,dense.shape[1]//2)
                check_exact(summed(d),logits[changed]-logits[ref],f'Probe pair {domain}/{source}/{condition}')
                pair_rows.append(dict(domain=domain,source=source,condition=condition,reference_probe=probes.probe_id.iloc[ref],changed_probe=probes.probe_id.iloc[changed],before=scores[ref],after=scores[changed],probability_delta=scores[changed]-scores[ref],logit_delta=logits[changed]-logits[ref],passed=bool(scores[changed]-scores[ref]>1e-8),**d))
    pairs=pd.DataFrame(pair_rows)
    cols=['tfidf_logit','action_logit','context_logit']
    oof_summary=oof.groupby('error_type').agg(n=('gate_score','size'),mean_gate_score=('gate_score','mean'),**{c:(c,'mean') for c in cols}).reset_index()
    pair_summary=pairs.groupby(['condition','source']).agg(n=('passed','size'),passed=('passed','sum'),mean_probability_delta=('probability_delta','mean'),mean_logit_delta=('logit_delta','mean'),**{c:(c,'mean') for c in cols}).reset_index()
    for suffix,frame in [('oof',oof),('probe_pairs',pairs),('oof_summary',oof_summary),('probe_summary',pair_summary)]:
        frame.to_csv(RESULTS/(PREFIX+'_'+suffix+'.csv'),index=False)
    print('\n====== OOF GATE CONTRIBUTIONS ======\n'+oof_summary.round(5).to_string(index=False))
    print('\n====== PROBE LOGIT CHANGE BY FEATURE BLOCK ======\n'+pair_summary.round(5).to_string(index=False))
    print('\n====== FAILED PROBES: MOST NEGATIVE LEXICAL CONTRIBUTIONS ======')
    print(pairs.loc[~pairs.passed,['domain','source','condition','logit_delta','top_negative_terms']].to_string(index=False))
    print('\nSaved four reports. Signed sums are log-odds contributions, not calibrated risks or causal evidence. No tuning or dev labels.')

if __name__=='__main__': main()
