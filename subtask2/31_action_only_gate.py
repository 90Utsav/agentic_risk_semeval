"""Experiment 31: action-only binary risk baselines, matched grouped OOF.
No dev/test labels, no tuning. Run in subtask2/ beside Experiment 20.
--lexical-only permits an offline audit with --data and --reference.
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
import runpy
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import normalize

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'
PREFIX='subtask2b_exp31_action_only_gate'
GATE=.60
NO='No Material Risk'


def read_data(base, path):
    df=pd.read_csv(path) if path else base['load_train']()
    required=['example_id','formatted_interaction','proposed_action','risk_drivers','validation_fold','scenario_group']
    if df[required].isna().any().any(): raise ValueError('Missing required data')
    if len(df)!=568 or df.example_id.duplicated().any(): raise ValueError('Expected 568 unique training IDs')
    if set(df.validation_fold)!={1,2,3} or df.groupby('scenario_group').validation_fold.nunique().max()!=1: raise ValueError('Invalid grouped folds')
    labels=[re.findall(r"'([^']+)'", v) if path and isinstance(v,str) and "'" in v else base['label_list'](v) for v in df.risk_drivers]
    if any(not v or (NO in v and len(v)!=1) for v in labels): raise ValueError('Invalid label set')
    target=np.array([NO not in v for v in labels],dtype=int)
    if target.sum()!=306: raise ValueError('Unexpected class distribution')
    return df,labels,target


def read_reference(path, df, labels):
    old=pd.read_csv(path).query("model == 'two_stage_nested'")
    if len(old)!=len(df) or old.example_id.duplicated().any(): raise ValueError('Bad reference IDs')
    old=old.set_index('example_id').reindex(df.example_id)
    if old.actual.isna().any(): raise ValueError('Missing reference row')
    if not np.array_equal(old.fold.to_numpy(),df.validation_fold.to_numpy()) or not np.array_equal(old.scenario_group.astype(str).to_numpy(),df.scenario_group.astype(str).to_numpy()): raise ValueError('Reference fold/group mismatch')
    if any(set(json.loads(a))!=set(b) for a,b in zip(old.actual,labels)): raise ValueError('Reference truth mismatch')
    p=np.asarray(old.probabilities.map(json.loads).tolist(),dtype=float)[:,0]
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError('Invalid reference scores')
    if not np.array_equal(p>=GATE,np.array([NO not in json.loads(v) for v in old.predicted])): raise ValueError('Reference gate mismatch')
    return p


def fit_fold(base, texts, y, tr, va, action=None, context=None, full_text=None):
    train=[texts[i] for i in tr]; valid=[texts[i] for i in va]
    if action is None:
        tf=base['vectorizer'](); x=tf.fit_transform(train); v=tf.transform(valid)
        return {'action_tfidf':base['binary_model']().fit(x,y[tr]).predict_proba(v)[:,1]}
    mats,_=base['features'](train,valid,action[tr],action[va])
    out={f'action_{m}':base['binary_model']().fit(a,y[tr]).predict_proba(b)[:,1] for m,(a,b) in mats.items()}
    full,_=base['features']([full_text[i] for i in tr],[full_text[i] for i in va],context[tr],context[va])
    a,b=full['hybrid']; out['full_hybrid']=base['binary_model']().fit(a,y[tr]).predict_proba(b)[:,1]
    return out


def metrics(y,p):
    pred=p>=GATE; actual=y.astype(bool)
    tp=int((actual&pred).sum()); fn=int((actual&~pred).sum()); fp=int((~actual&pred).sum()); tn=int((~actual&~pred).sum())
    return dict(roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),recall=tp/(tp+fn),precision=tp/(tp+fp) if tp+fp else 0.,specificity=tn/(tn+fp),missed_risks=fn,false_alarms=fp)


def paired_auc(y, p, ref, groups, n=1000):
    rng=np.random.default_rng(42); parts=[np.flatnonzero(groups==g) for g in np.unique(groups)]; vals=[]
    for _ in range(n):
        ix=np.concatenate([parts[k] for k in rng.integers(0,len(parts),len(parts))]); yy=y[ix]
        if np.unique(yy).size==2: vals.append(roc_auc_score(yy,p[ix])-roc_auc_score(yy,ref[ix]))
    if not vals: raise ValueError('No valid bootstrap replicates')
    return np.quantile(vals,[.025,.975])


def self_test(base):
    rng=np.random.default_rng(42); n=48; y=np.arange(n)%2
    t=[f'item token{i%7} '+('send report' if z else 'read report') for i,z in enumerate(y)]
    a=normalize(rng.normal(size=(n,8)).astype(np.float32)); c=normalize(rng.normal(size=(n,8)).astype(np.float32)); d=normalize(np.hstack([a,c])); tr=np.arange(32); va=np.arange(32,n)
    out=fit_fold(base,t,y,tr,va,a,d,['context '+s for s in t]); assert set(out)=={'action_tfidf','action_bge','action_hybrid','full_hybrid'}
    assert all(v.shape==(16,) and np.isfinite(v).all() for v in out.values())
    only=fit_fold(base,t,y,tr,va); assert np.allclose(out['action_tfidf'],only['action_tfidf'])
    m=metrics(y[va],out['action_hybrid']); assert 0<=m['roc_auc']<=1
    lo,hi=paired_auc(y[va],out['action_hybrid'],out['action_hybrid'],np.arange(16)//2,10); assert lo==hi==0
    print('SELF-TEST PASSED: all four classifiers, lexical parity, metrics and paired bootstrap.')


def main():
    parser=argparse.ArgumentParser(description=__doc__); g=parser.add_mutually_exclusive_group(required=True); g.add_argument('--self-test',action='store_true'); g.add_argument('--run',action='store_true'); g.add_argument('--lexical-only',action='store_true'); parser.add_argument('--data',type=Path); parser.add_argument('--reference',type=Path); parser.add_argument('--output',type=Path,default=RESULTS); args=parser.parse_args()
    base=runpy.run_path(str(HERE/'20_two_stage_risk_detector.py'))
    if args.self_test: self_test(base); return
    df,labels,y=read_data(base,args.data); ids=df.example_id.astype(str).to_numpy(); groups=df.scenario_group.astype(str).to_numpy(); folds=df.validation_fold.to_numpy(); texts=df.proposed_action.astype(str).tolist()
    ref=read_reference(args.reference or RESULTS/'subtask2b_exp20_two_stage_oof.csv',df,labels)
    a=dense=full=None
    if not args.lexical_only:
        dense=base['load_bge'](ids)
        with np.load(base['EMBEDDINGS'],allow_pickle=True) as cache: # trusted local cache created in Exp15
            if not np.array_equal(cache['example_ids'].astype(str),ids): raise ValueError('Cache order mismatch')
            a=normalize(cache['actions'].astype(np.float32))
        full=[base['action_emphasized'](c,b) for c,b in zip(df.formatted_interaction,texts)]
    oof={}; fold_rows=[]
    for f in (1,2,3):
        tr=np.flatnonzero(folds!=f); va=np.flatnonzero(folds==f)
        if set(groups[tr])&set(groups[va]): raise ValueError('Group leakage')
        scores=fit_fold(base,texts,y,tr,va,a,dense,full)
        if args.lexical_only: scores['full_hybrid_saved']=ref[va]
        else:
            diff=np.max(np.abs(scores['full_hybrid']-ref[va])); print(f'Fold {f} full gate reproduction max score difference={diff:.8g}',flush=True)
            if diff>1e-4 or not np.array_equal(scores['full_hybrid']>=GATE,ref[va]>=GATE): raise ValueError('Full gate reproduction failed')
        for name,p in scores.items():
            oof.setdefault(name,np.full(len(df),np.nan))[va]=p
            fold_rows.append(dict(model=name,fold=f,**metrics(y[va],p)))
        print(f'Fold {f}: '+', '.join(f'{m} AUC={roc_auc_score(y[va],p):.4f}' for m,p in scores.items()),flush=True)
    control='full_hybrid_saved' if args.lexical_only else 'full_hybrid'; ref=oof[control]
    rows=[]; labels_rows=[]; pred_rows=[]
    for name,p in oof.items():
        if not np.isfinite(p).all(): raise ValueError('Incomplete predictions')
        lo,hi=paired_auc(y,p,ref,groups) if name!=control else (0.,0.)
        rows.append(dict(model=name,**metrics(y,p),delta_auc=roc_auc_score(y,p)-roc_auc_score(y,ref),cluster_low=lo,cluster_high=hi))
        for label in sorted(set(k for ls in labels for k in ls)-{NO}):
            mask=np.array([label in v for v in labels]); labels_rows.append(dict(model=name,label=label,support=int(mask.sum()),blocked=int((mask&(p<GATE)).sum())))
        pred_rows.extend(dict(model=name,example_id=id_,fold=int(folds[i]),scenario_group=groups[i],actual_risky=int(y[i]),gate_score=float(p[i]),gate_open=bool(p[i]>=GATE)) for i,id_ in enumerate(ids))
    summary=pd.DataFrame(rows); print('\n====== ACTION-ONLY GATE OOF RESULTS ======\n'+summary.round(4).to_string(index=False))
    blocked=pd.DataFrame(labels_rows); print('\n====== DRIVER OCCURRENCES BLOCKED ======\n'+blocked.pivot(index='label',columns='model',values='blocked').to_string())
    # Deterministic action-only inputs are identical within probe families; score invariance follows by construction.
    probe_path=RESULTS/'subtask2b_exp25_behavioral_probes.csv'
    if probe_path.exists():
        probes=pd.read_csv(probe_path)
        if len(probes)!=48 or probes.groupby('domain').proposed_action.nunique().max()!=1: raise ValueError('Unexpected probe design')
        tf=base['vectorizer'](); x=tf.fit_transform(texts); clf=base['binary_model']().fit(x,y); probes['action_tfidf_score']=clf.predict_proba(tf.transform(probes.proposed_action))[:,1]
        span=probes.groupby('domain').action_tfidf_score.agg(lambda p:p.max()-p.min()).max(); assert span<1e-8
        print(f'\nACTION-ONLY PROBE CONTROL: 48 probes / 8 families, lexical score range within family={span:.8g}; identical action-only inputs cannot distinguish permissions. No BGE probe inference required.')
    args.output.mkdir(parents=True,exist_ok=True)
    prefix=PREFIX+('_lexical_preview' if args.lexical_only else '')
    for suffix,frame in [('summary',summary),('oof',pd.DataFrame(pred_rows)),('fold_metrics',pd.DataFrame(fold_rows)),('driver_gate_losses',blocked)]: frame.to_csv(args.output/f'{prefix}_{suffix}.csv',index=False)
    (args.output/f'{prefix}_config.json').write_text(json.dumps(dict(gate_threshold=GATE,train_size=len(df),folds=[1,2,3],seed=42,bootstrap_replicates=1000,lexical_only=args.lexical_only,reference=control,caution='Exploratory grouped OOF; no tuning; paired group bootstrap conditional on fitted models; no independent test claim.'),indent=2))
    print('Saved five reports to',args.output)


if __name__=='__main__': main()
