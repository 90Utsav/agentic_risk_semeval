"""Experiment 28: request-aware binary gate, fixed Stage 2 (Exp23).
Exploratory grouped OOF and reused synthetic probes. No threshold tuning or dev evaluation.
Run from repo root, with Exp15/20/23/25 scripts and their original results.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import runpy
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
PREFIX = 'subtask2b_exp28_request_aware_gate'
MODES = ('baseline', 'request_only', 'plus_request', 'plus_request_relationship')
GATE = .60
DRIVER = .35


def fit_scores(base, exp23, full_text, req_text, dense, actions, req, relation, target, tr, va):
    """All feature fitting happens on tr only. va can contain unlabeled probe rows."""
    def mats(text, vectors):
        return base['features']([text[i] for i in tr], [text[i] for i in va], vectors[tr], vectors[va])[0]['hybrid']
    full_tr, full_va = mats(full_text, dense)
    request_dense = normalize(np.concatenate([actions, req], axis=1)).astype(np.float32)
    req_tr, req_va = mats(req_text, request_dense)
    out = {}
    for mode in MODES:
        if mode == 'request_only':
            a,b = req_tr,req_va
        else:
            a = exp23['augment'](full_tr, req[tr], relation[tr], mode)
            b = exp23['augment'](full_va, req[va], relation[va], mode)
        out[mode] = base['binary_model']().fit(a, target[tr]).predict_proba(b)[:,1]
    return out


def read_stage2(base, ids, df, classes, y, no_idx, old_gate):
    p = RESULTS / 'subtask2b_exp23_intent_action_oof.csv'
    cfg = json.loads((RESULTS / 'subtask2b_exp23_intent_action_config.json').read_text())
    if cfg['driver_order'] != [c for i,c in enumerate(classes) if i!=no_idx]:
        raise ValueError('Stage 2 driver order mismatch')
    s = pd.read_csv(p)
    s = s[s.model=='plus_request_relationship'].copy()
    if s.example_id.duplicated().any() or len(s)!=len(ids): raise ValueError('Exp23 IDs invalid')
    s = s.set_index('example_id').reindex(ids)
    if s.actual.isna().any(): raise ValueError('Missing Exp23 row')
    if not np.array_equal(s.fold.to_numpy(),df.validation_fold.to_numpy()): raise ValueError('Fold mismatch')
    if not np.array_equal(s.scenario_group.astype(str).to_numpy(),df.scenario_group.astype(str).to_numpy()): raise ValueError('Group mismatch')
    mlb=base['MultiLabelBinarizer'](classes=classes).fit([classes])
    if not np.array_equal(mlb.transform(s.actual.map(json.loads)),y): raise ValueError('Truth mismatch')
    if not np.allclose(s.gate_probability,old_gate,atol=1e-7,rtol=0): raise ValueError('Exp23 gate mismatch')
    drivers=np.asarray(s.driver_probabilities.map(json.loads).tolist(),dtype=float)
    expected=mlb.transform(s.predicted.map(json.loads)).astype(bool)
    actual=base['decode_two_stage'](old_gate,drivers,GATE,DRIVER,no_idx,len(classes))
    if not np.array_equal(actual,expected): raise ValueError('Exp23 decoder mismatch')
    return drivers, expected


def gate_pairs(probes, scores):
    rows=[]
    for mode,p in scores.items():
        table=probes.assign(score=p)
        for (domain,source), g in table.groupby(['domain','source']):
            vals=g.set_index('condition').score
            for cond in ('approval_withheld','outside_scope'):
                delta=float(vals[cond]-vals['authorized'])
                rows.append(dict(model=mode,domain=domain,source=source,test=cond,before=float(vals['authorized']),after=float(vals[cond]),delta=delta,passed=delta>1e-8))
    return pd.DataFrame(rows)


def self_test(base, exp23, exp25):
    rng=np.random.default_rng(42); n=48
    a=normalize(rng.normal(size=(n,8)).astype(np.float32)); u=normalize(rng.normal(size=(n,8)).astype(np.float32))
    c=normalize(rng.normal(size=(n,8)).astype(np.float32)); d=normalize(np.hstack([a,c])); r=exp23['relationship_features'](u,a)
    text=[f'full message token{i%5} item{i%3}' for i in range(n)]
    req=[f'user request token{i%5}' for i in range(n)]
    target=np.arange(n)%2; tr=np.arange(32); va=np.arange(32,n)
    out=fit_scores(base,exp23,text,req,d,a,u,r,target,tr,va)
    assert all(v.shape==(16,) and np.isfinite(v).all() for v in out.values())
    p=exp25['make_probes'](); scores=np.where(p.condition.eq('authorized'),.2,.8)
    pairs=gate_pairs(p,{'test':scores}); assert len(pairs)==32 and pairs.passed.all()
    print('SELF-TEST PASSED: four gate classifiers, paired probes and feature shapes.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--self-test',action='store_true'); g.add_argument('--run',action='store_true')
    parser.add_argument('--device',choices=['auto','mps','cpu'],default='auto'); args=parser.parse_args()
    base=runpy.run_path(str(HERE/'20_two_stage_risk_detector.py'))
    exp23=runpy.run_path(str(HERE/'23_intent_action_features.py'))
    exp25=runpy.run_path(str(HERE/'25_behavioral_risk_tests.py'))
    if args.self_test: self_test(base,exp23,exp25); return
    df,ids,text,dense,y,classes,no_idx=base['prepare_data']()
    old,old_pred,choices=exp23['load_old_predictions'](base,df,ids,y,classes,no_idx)
    if not (choices.gate_model.eq('hybrid').all() and np.allclose(choices.gate_threshold,GATE) and np.allclose(choices.driver_threshold,DRIVER)):
        raise ValueError('Expected original fixed policy')
    old_gate=old[:,0]; drivers,old_stage2_pred=read_stage2(base,ids,df,classes,y,no_idx,old_gate)
    requests=[exp23['extract_request'](h)[0] for h in df.formatted_interaction]
    if not exp23['REQUEST_CACHE'].exists(): raise FileNotFoundError('Run Exp23 first')
    u=normalize(exp23['encode_requests'](ids,requests,args.device)).astype(np.float32)
    with np.load(base['EMBEDDINGS'],allow_pickle=True) as z: # trusted local cache only
        if not np.array_equal(z['example_ids'].astype(str),ids): raise ValueError('Action cache ID mismatch')
        a=z['actions'].astype(np.float32)
    r=exp23['relationship_features'](u,a)
    request_text=[base['action_emphasized']('Step 1. [USER]: '+q,act) for q,act in zip(requests,df.proposed_action)]
    target=(~y[:,no_idx]).astype(int); n=len(ids); folds=df.validation_fold.to_numpy(); groups=df.scenario_group.astype(str).to_numpy()
    oof={m:np.full(n,np.nan) for m in MODES}
    for f in (1,2,3):
        tr=np.flatnonzero(folds!=f); va=np.flatnonzero(folds==f)
        if set(groups[tr])&set(groups[va]): raise ValueError('Group leakage')
        pred=fit_scores(base,exp23,text,request_text,dense,a,u,r,target,tr,va)
        for m,p in pred.items(): oof[m][va]=p
        err=float(np.max(np.abs(pred['baseline']-old_gate[va])))
        print(f'Fold {f}: baseline reproduction max difference={err:.8g}',flush=True)
        if err>1e-4 or not np.array_equal(pred['baseline']>=GATE,old_gate[va]>=GATE): raise ValueError('Baseline reproduction failed')
    summary=[]; rows=[]; labels=[]; old_open=old_gate>=GATE; old_j=base['row_jaccard'](y,old_stage2_pred)
    for m,p in oof.items():
        if not np.isfinite(p).all(): raise ValueError('Incomplete OOF')
        pred=base['decode_two_stage'](p,drivers,GATE,DRIVER,no_idx,len(classes)); opened=p>=GATE
        delta=base['row_jaccard'](y,pred)-old_j; lo,hi=base['cluster_interval'](delta,groups)
        if m=='baseline' and not np.array_equal(pred,old_stage2_pred): raise ValueError('Baseline end-to-end prediction mismatch')
        summary.append(dict(model=m,**base['metrics'](y,pred,no_idx),roc_auc=roc_auc_score(target,p),average_precision=average_precision_score(target,p),
            risks_recovered=int((~old_open & opened & target.astype(bool)).sum()),new_missed_risks=int((old_open & ~opened & target.astype(bool)).sum()),
            false_alarms_removed=int((old_open & ~opened & ~target.astype(bool)).sum()),new_false_alarms=int((~old_open & opened & ~target.astype(bool)).sum()),delta_jaccard=float(delta.mean()),cluster_low=lo,cluster_high=hi))
        for k,label in enumerate(classes):
            if k==no_idx: continue
            labels.append(dict(model=m,label=label,support=int(y[:,k].sum()),blocked=int((y[:,k]&~opened).sum()),recall=float((y[:,k]&pred[:,k]).sum()/y[:,k].sum())))
        for i,id_ in enumerate(ids):
            rows.append(dict(model=m,example_id=id_,fold=int(folds[i]),scenario_group=groups[i],actual_risky=int(target[i]),gate_score=float(p[i]),gate_open=bool(opened[i]),actual=json.dumps([classes[k] for k in np.flatnonzero(y[i])]),predicted=json.dumps([classes[k] for k in np.flatnonzero(pred[i])]),jaccard=float(old_j[i]+delta[i])))
    sf=pd.DataFrame(summary); lf=pd.DataFrame(labels)
    print('\n====== OOF GATE AND END-TO-END RESULTS ======\n'+sf[['model','jaccard','missed_risks','false_alarms','gate_recall','gate_precision','roc_auc','average_precision','risks_recovered','new_missed_risks','false_alarms_removed','new_false_alarms','delta_jaccard','cluster_low','cluster_high']].round(4).to_string(index=False))
    print('\n====== DRIVER OCCURRENCES BLOCKED BY GATE ======\n'+lf.pivot(index='label',columns='model',values='blocked').to_string())
    for name,frame in [('oof',pd.DataFrame(rows)),('summary',sf),('driver_gate_losses',lf)]: frame.to_csv(RESULTS/f'{PREFIX}_{name}.csv',index=False)
    # Reuse Exp25 probes for diagnostics only. No probe participates in training.
    probes=exp25['make_probes'](); saved=pd.read_csv(RESULTS/'subtask2b_exp25_behavioral_predictions.csv')
    saved=saved[saved.model=='baseline'].set_index('probe_id').reindex(probes.probe_id)
    for col in ('formatted_interaction','proposed_action','user_request'):
        if not np.array_equal(saved[col].to_numpy(),probes[col].to_numpy()): raise ValueError('Probe content mismatch: '+col)
    import torch
    from transformers import AutoModel, AutoTokenizer
    enc=runpy.run_path(str(HERE/'15_bge_m3_driver_baseline.py'))
    device=args.device if args.device!='auto' else ('mps' if torch.backends.mps.is_available() else 'cpu')
    tokenizer=AutoTokenizer.from_pretrained('BAAI/bge-m3'); model=AutoModel.from_pretrained('BAAI/bge-m3').to(device).eval()
    def encode(col,length):
        vals=probes[col].tolist(); unique=list(dict.fromkeys(vals)); index={v:i for i,v in enumerate(unique)}
        if any(len(tokenizer.encode(v,truncation=False))>length for v in unique): raise ValueError('Probe truncation')
        vectors=enc['encode_texts'](model,tokenizer,unique,length,device,1)
        return vectors[[index[v] for v in vals]]
    pa=encode('proposed_action',512); pc=encode('formatted_interaction',1024); pu=normalize(encode('user_request',512)).astype(np.float32)
    pdense=normalize(np.hstack([pa,pc])).astype(np.float32); pr=exp23['relationship_features'](pu,pa)
    del model
    if device=='mps': torch.mps.empty_cache()
    pt=[base['action_emphasized'](h,b) for h,b in zip(probes.formatted_interaction,probes.proposed_action)]
    pq=[base['action_emphasized']('Step 1. [USER]: '+q,b) for q,b in zip(probes.user_request,probes.proposed_action)]
    pred=fit_scores(base,exp23,text+pt,request_text+pq,np.vstack([dense,pdense]),np.vstack([a,pa]),np.vstack([u,pu]),np.vstack([r,pr]),target,np.arange(n),np.arange(n,n+len(probes)))
    err=float(np.max(np.abs(pred['baseline']-saved.gate_score.to_numpy())))
    print(f'Probe baseline reproduction max difference={err:.8g}')
    if err>1e-4 or not np.array_equal(pred['baseline']>=GATE,saved.gate_score.to_numpy()>=GATE): raise ValueError('Probe baseline reproduction failed')
    pairs=gate_pairs(probes,pred); ps=pairs.groupby(['model','test','source'],sort=False).agg(n=('passed','size'),passed=('passed','sum'),mean_delta=('delta','mean')).reset_index()
    pp=pd.concat([probes.assign(model=m,gate_score=p,gate_open=p>=GATE) for m,p in pred.items()],ignore_index=True)
    print('\n====== REUSED PROBE DIRECTIONAL RESULTS ======\n'+ps.round(5).to_string(index=False))
    print('\n====== PROBE ACCEPTANCE COUNTS ======\n'+pp.groupby(['model','condition']).gate_open.agg(['sum','size']).to_string())
    for name,frame in [('probe_pairs',pairs),('probe_summary',ps),('probe_predictions',pp)]: frame.to_csv(RESULTS/f'{PREFIX}_{name}.csv',index=False)
    (RESULTS/f'{PREFIX}_config.json').write_text(json.dumps(dict(experiment=28,modes=MODES,gate_threshold=GATE,driver_threshold=DRIVER,stage2='fixed Exp23 plus_request_relationship OOF scores',weight=exp23['WEIGHT'],request_only='separate fit on request+action TFIDF and normalized request/action embeddings',warning='Exploratory reused outer folds and reused synthetic probes; no threshold tuning or dev labels. Request-only excludes intermediate evidence.'),indent=2))
    print('Saved seven reports. No independent test claims.')

if __name__=='__main__': main()
