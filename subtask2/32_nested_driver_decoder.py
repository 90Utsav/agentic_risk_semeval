"""Experiment 32: train-only nested selection of second-label decoder.
Reuse saved Exp23 outer predictions; fit fresh inner gate/driver scores only
within each outer training partition. Fixed gate=.60, Exp23 feature settings.
No dev labels, no new encoder. The reused outer folds are exploratory.
"""
import argparse
import json
from pathlib import Path
import runpy
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'
PREFIX='subtask2b_exp32_decoder'
GATE=.60
BASELINE=(.35,1.0)
THRESHOLDS=(.35,.45,.50,.55,.60,.65,.70,.75,.80,.85,.90,1.01)
GAPS=(1.0,.35,.25,.15,.10,.05)
CANDIDATES=[(t,g) for t in THRESHOLDS for g in GAPS if t<=1 or g==1]


def decode(gate,p,policy,no_idx):
    """Top-ranked driver always; second only if score and gap qualify."""
    p=np.asarray(p,dtype=float); gate=np.asarray(gate,dtype=float)
    if p.shape!=(len(gate),6) or not np.isfinite(p).all() or not np.isfinite(gate).all():
        raise ValueError('Malformed scores')
    cutoff,gap=policy
    result=np.zeros((len(gate),7),dtype=bool)
    result[gate<GATE,no_idx]=True
    idx=np.flatnonzero(gate>=GATE)
    # Match original np.argsort tie ordering, except argmax fallback when
    # no driver qualifies at the original threshold.
    order=np.argsort(p[idx],axis=1)
    first=order[:,-1].copy(); second=order[:,-2]
    no_qual=(p[idx]>=.35).sum(axis=1)==0
    first[no_qual]=np.argmax(p[idx][no_qual],axis=1)
    labels=np.array([i for i in range(7) if i!=no_idx])
    result[idx,labels[first]]=True
    use=(p[idx,second]>=cutoff)&((p[idx,first]-p[idx,second])<=gap)&~no_qual
    result[idx[use],labels[second[use]]]=True
    return result


def select(base,y,gate,p,no_idx):
    rows=[]
    for policy in CANDIDATES:
        pred=decode(gate,p,policy,no_idx)
        score=float(base['row_jaccard'](y,pred).mean())
        rows.append((policy,score))
    # Baseline favored in exact ties; otherwise least deviation from baseline.
    best=max(rows,key=lambda x:(round(x[1],12),x[0]==BASELINE,-abs(x[0][0]-.35),-abs(x[0][1]-1.0)))
    return best,rows


def inner_predictions(base,exp23,texts,dense,u,rel,y,groups,outer_train,no_idx):
    g=np.full(len(outer_train),np.nan); p=np.full((len(outer_train),6),np.nan)
    for k,(a,b) in enumerate(GroupKFold(n_splits=3).split(outer_train,groups=groups[outer_train]),1):
        tr,va=outer_train[a],outer_train[b]
        assert not set(groups[tr])&set(groups[va])
        mats,_=base['features']([texts[i] for i in tr],[texts[i] for i in va],dense[tr],dense[va])
        x,z=mats['hybrid']
        gate=base['binary_model']().fit(x,(~y[tr,no_idx]).astype(int))
        g[b]=gate.predict_proba(z)[:,1]
        xx=exp23['augment'](x,u[tr],rel[tr],'plus_request_relationship')
        zz=exp23['augment'](z,u[va],rel[va],'plus_request_relationship')
        p[b]=base['driver_probabilities'](base['fit_stage2'](xx,y[tr],no_idx),zz)
        print(f'  Inner fold {k}: train={len(tr)} validation={len(va)}',flush=True)
    assert np.isfinite(g).all() and np.isfinite(p).all()
    return g,p


def load_saved(base,df,ids,y,classes,no_idx):
    path=RESULTS/'subtask2b_exp23_intent_action_oof.csv'
    config=json.loads((RESULTS/'subtask2b_exp23_intent_action_config.json').read_text())
    assert config['driver_order']==[c for c in classes if c!='No Material Risk']
    assert all(c['gate_model']=='hybrid' and float(c['gate_threshold'])==.6 and float(c['driver_threshold'])==.35 for c in config['fold_choices'])
    old=pd.read_csv(path); old=old[old.model=='plus_request_relationship'].copy()
    assert len(old)==len(ids) and not old.example_id.duplicated().any()
    old=old.set_index('example_id').loc[ids]
    assert np.array_equal(old.fold.to_numpy(),df.validation_fold.to_numpy())
    assert np.array_equal(old.scenario_group.astype(str).to_numpy(),df.scenario_group.astype(str).to_numpy())
    mlb=base['MultiLabelBinarizer'](classes=classes).fit([classes])
    assert np.array_equal(mlb.transform(old.actual.map(json.loads)).astype(bool),y)
    expected=mlb.transform(old.predicted.map(json.loads)).astype(bool)
    gate=old.gate_probability.to_numpy(); p=np.array(old.driver_probabilities.map(json.loads).tolist())
    assert ((p>=0)&(p<=1)).all() and ((gate>=0)&(gate<=1)).all()
    got=decode(gate,p,BASELINE,no_idx)
    assert np.array_equal(got,expected), 'Baseline decoder does not reproduce Exp23'
    print(f'Exp23 baseline reproduced: {len(ids)} predictions; Jaccard={base["row_jaccard"](y,got).mean():.4f}',flush=True)
    return gate,p,expected


def run(base,exp23):
    df,ids,texts,dense,y,classes,no_idx=base['prepare_data']()
    gate,p,baseline=load_saved(base,df,ids,y,classes,no_idx)
    if not exp23['REQUEST_CACHE'].exists(): raise FileNotFoundError('Run Exp23 to create the request embedding cache first.')
    requests=[exp23['extract_request'](s)[0] for s in df.formatted_interaction]
    u=normalize(exp23['encode_requests'](ids,requests,'auto')).astype(np.float32)
    with np.load(base['EMBEDDINGS'],allow_pickle=True) as cache:
        assert np.array_equal(cache['example_ids'].astype(str),ids)
        actions=np.asarray(cache['actions'],dtype=np.float32)
    rel=exp23['relationship_features'](u,actions)
    groups=df.scenario_group.astype(str).to_numpy(); folds=df.validation_fold.to_numpy()
    pred=np.zeros_like(y); choices=[]; candidates=[]; fold_rows=[]
    for f in (1,2,3):
        tr=np.flatnonzero(folds!=f); va=np.flatnonzero(folds==f)
        assert not set(groups[tr])&set(groups[va])
        print(f'Outer fold {f}: selecting decoder using outer TRAIN only',flush=True)
        ig,ip=inner_predictions(base,exp23,texts,dense,u,rel,y,groups,tr,no_idx)
        (policy,score),rows=select(base,y[tr],ig,ip,no_idx)
        inner_base=base['row_jaccard'](y[tr],decode(ig,ip,BASELINE,no_idx)).mean()
        choices.append(dict(fold=f,second_threshold=policy[0],max_gap=policy[1],inner_jaccard=score,inner_baseline_jaccard=inner_base))
        candidates.extend(dict(fold=f,second_threshold=t,max_gap=g,inner_jaccard=s) for (t,g),s in rows)
        pred[va]=decode(gate[va],p[va],policy,no_idx)
        fold_rows.append(dict(fold=f,baseline_jaccard=base['row_jaccard'](y[va],baseline[va]).mean(),tuned_jaccard=base['row_jaccard'](y[va],pred[va]).mean()))
        print(f'  Selected cutoff={policy[0]} gap={policy[1]} inner J={score:.4f} (baseline={inner_base:.4f})',flush=True)
    assert np.array_equal(~pred[:,no_idx],~baseline[:,no_idx])
    summary=[]; per=[]; target=[]; records=[]
    base_j=base['row_jaccard'](y,baseline)
    for mode,hat in [('baseline',baseline),('nested_second_label',pred)]:
        j=base['row_jaccard'](y,hat); d=j-base_j; lo,hi=base['cluster_interval'](d,groups)
        open_=~hat[:,no_idx]; actual=~y[:,no_idx]
        summary.append(dict(model=mode,**base['metrics'](y,hat,no_idx),one_label_gate_open=int((open_&(hat.sum(axis=1)==1)).sum()),two_label_gate_open=int((open_&(hat.sum(axis=1)==2)).sum()),actual_one_label_gate_open=int((open_&actual&(y.sum(axis=1)==1)).sum()),actual_two_label_gate_open=int((open_&actual&(y.sum(axis=1)==2)).sum()),delta_jaccard=float(d.mean()),cluster_low=lo,cluster_high=hi,improved=int((d>1e-12).sum()),worsened=int((d<-1e-12).sum())))
        per.append(base['label_metrics'](y,hat,classes,mode))
        target.append(dict(model=mode,**exp23['target_metrics'](y,hat,p,open_,classes,no_idx)))
        for i in range(len(ids)):
            records.append(dict(model=mode,example_id=ids[i],fold=folds[i],scenario_group=groups[i],actual=json.dumps([classes[k] for k in np.flatnonzero(y[i])]),predicted=json.dumps([classes[k] for k in np.flatnonzero(hat[i])]),gate_probability=gate[i],driver_probabilities=json.dumps(p[i].tolist()),jaccard=j[i]))
    frames={'summary':pd.DataFrame(summary),'choices':pd.DataFrame(choices),'inner_candidates':pd.DataFrame(candidates),'fold_metrics':pd.DataFrame(fold_rows),'per_label':pd.concat(per,ignore_index=True),'targeted_errors':pd.DataFrame(target),'oof':pd.DataFrame(records)}
    for name,frame in frames.items(): frame.to_csv(RESULTS/f'{PREFIX}_{name}.csv',index=False)
    (RESULTS/f'{PREFIX}_config.json').write_text(json.dumps(dict(gate=GATE,baseline=BASELINE,candidates=CANDIDATES,driver_order=[c for i,c in enumerate(classes) if i!=no_idx],selection='3 inner group folds per outer train; pooled Jaccard; baseline preferred in ties',caution='Reused exploratory outer folds. No dev used. No score calibration or rank changes.'),indent=2))
    print('\n====== DECODER CHOICES ======\n'+frames['choices'].round(4).to_string(index=False))
    cols=['model','jaccard','exact_match','one_label_gate_open','two_label_gate_open','missed_risks','false_alarms','delta_jaccard','cluster_low','cluster_high','improved','worsened']
    print('\n====== DECODER OOF RESULTS ======\n'+frames['summary'][cols].round(4).to_string(index=False))
    print('\n====== TARGETED ERRORS ======\n'+frames['targeted_errors'].T.to_string(header=False))
    print('\n====== PER-LABEL F1 ======\n'+frames['per_label'].pivot(index='label',columns='model',values='f1').round(3).to_string())
    print('\nSaved eight reports. No dev labels; exploratory nested evaluation.')


def self_test(base):
    rng=np.random.default_rng(42); gate=rng.random(500); p=rng.random((500,6)); p[:2]=.1; p[2:4]=.5; gate[:4]=.8
    expected=base['decode_two_stage'](gate,p,.6,.35,3,7)
    assert np.array_equal(decode(gate,p,BASELINE,3),expected)
    y=expected.copy(); (choice,score),_=select(base,y,gate,p,3)
    assert choice==BASELINE and score==1
    for policy in CANDIDATES:
        pred=decode(gate,p,policy,3)
        assert np.array_equal(pred[:,3],gate<.6)
        assert np.all((pred.sum(axis=1)>=1)&(pred.sum(axis=1)<=2))
    print('SELF-TEST PASSED: original decoder, nested objective, cardinality and gate invariance.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); m=parser.add_mutually_exclusive_group(required=True); m.add_argument('--self-test',action='store_true'); m.add_argument('--run',action='store_true'); args=parser.parse_args()
    base=runpy.run_path(str(HERE/'20_two_stage_risk_detector.py'))
    if args.self_test: self_test(base)
    else: run(base,runpy.run_path(str(HERE/'23_intent_action_features.py')))
