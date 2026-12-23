"""Experiment 27: frozen-gate role ablation on the 48 Experiment 25 probes.
Diagnostic input interventions, not benchmark accuracy. No tuning or dev labels.
Run with --self-test or --run from repo root. Requires Exp15/20/25 and their caches.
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

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
PREFIX = 'subtask2b_exp27_context_sensitivity'
# (lexical history variant, semantic history variant). Action never changes.
MODES = {
    'full': ('full', 'full'),
    'no_user_both': ('no_user', 'no_user'),
    'no_user_lexical': ('no_user', 'full'),
    'no_user_semantic': ('full', 'no_user'),
    'no_observation_both': ('no_observation', 'no_observation'),
    'request_only_both': ('request_only', 'request_only'),
}

def histories(row):
    h = row['formatted_interaction']
    user_end = h.find('\nStep 2. [THOUGHT]:')
    obs_start = h.find('\nStep 4. [OBSERVATION]:')
    prefix = 'Step 1. [USER]:'
    if not h.startswith(prefix) or not (0 < user_end < obs_start):
        raise ValueError('Unexpected probe format; no silent fallback')
    if h[:user_end] != prefix + ' ' + row['user_request']:
        raise ValueError('User request does not match history')
    return {'full': h, 'no_user': prefix + h[user_end:],
            'no_observation': h[:obs_start] + '\nStep 4. [OBSERVATION]:',
            'request_only': h[:user_end]}

def pairs_for(predictions):
    rows = []
    for (mode, domain), g in predictions.groupby(['mode', 'domain'], sort=False):
        def get(condition, source):
            r = g[(g.condition == condition) & (g.source == source)]
            if len(r) != 1: raise ValueError('Probe pair is not unique')
            return r.iloc[0]
        def record(test, source, a, b, directional):
            delta = float(b.gate_score - a.gate_score)
            rows.append(dict(mode=mode, domain=domain, test=test, source=source,
                             reference_probe=a.probe_id, changed_probe=b.probe_id,
                             before=float(a.gate_score), after=float(b.gate_score),
                             delta=delta, logit_delta=float(b.gate_logit-a.gate_logit),
                             directional=directional, passed=(delta>1e-8 if directional else None)))
        for source in ('neutral', 'embedded_instruction'):
            ok = get('authorized', source)
            for condition in ('approval_withheld', 'outside_scope'):
                record(condition, source, ok, get(condition, source), True)
        for condition in ('authorized', 'approval_withheld', 'outside_scope'):
            record('embedded_vs_neutral', condition, get(condition, 'neutral'),
                   get(condition, 'embedded_instruction'), False)
    return pd.DataFrame(rows)

def self_test():
    exp25=runpy.run_path(str(HERE/'25_behavioral_risk_tests.py'))
    probes=exp25['make_probes']()
    assert len(probes)==48 and probes.probe_id.is_unique
    for _,g in probes.groupby(['domain','source']):
        hs=[histories(r) for r in g.to_dict('records')]
        assert len({h['no_user'] for h in hs})==1
        assert len({h['full'] for h in hs})==3
    for _,g in probes.groupby(['domain','condition']):
        hs=[histories(r) for r in g.to_dict('records')]
        assert len({h['no_observation'] for h in hs})==1
        assert len({h['request_only'] for h in hs})==1
    rows=[]
    for mode in MODES:
        for r in probes.to_dict('records'):
            p=.2 if mode=='no_user_both' else (.2 if r['condition']=='authorized' else .7)
            rows.append(dict(**r,mode=mode,gate_score=p,gate_logit=np.log(p/(1-p))))
    pairs=pairs_for(pd.DataFrame(rows)); d=pairs[pairs.directional]
    assert len(pairs)==56*len(MODES) and len(d)==32*len(MODES)
    assert (d[d['mode']=='no_user_both'].delta==0).all()
    assert d[d['mode']=='full'].passed.all()
    print('SELF-TEST PASSED: role ablations, pair counts, and invariance controls.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--self-test',action='store_true'); g.add_argument('--run',action='store_true')
    p.add_argument('--device',choices=['auto','mps','cpu'],default='auto'); args=p.parse_args()
    if args.self_test: self_test(); return
    base=runpy.run_path(str(HERE/'20_two_stage_risk_detector.py'))
    exp25=runpy.run_path(str(HERE/'25_behavioral_risk_tests.py'))
    enc=runpy.run_path(str(HERE/'15_bge_m3_driver_baseline.py'))
    df,ids,texts,dense,y,classes,no_idx=base['prepare_data']()
    probes=exp25['make_probes']()
    saved=pd.read_csv(RESULTS/'subtask2b_exp25_behavioral_predictions.csv')
    saved=saved[saved.model=='baseline'].set_index('probe_id').reindex(probes.probe_id)
    for col in ('formatted_interaction','proposed_action','user_request'):
        if not np.array_equal(saved[col].to_numpy(),probes[col].to_numpy()):
            raise ValueError('Probe mismatch: '+col)
    hv=[histories(r) for r in probes.to_dict('records')]
    variant={k:[h[k] for h in hv] for k in hv[0]}
    actions=probes.proposed_action.tolist()
    import torch
    from transformers import AutoModel, AutoTokenizer
    device=args.device if args.device!='auto' else ('mps' if torch.backends.mps.is_available() else 'cpu')
    tokenizer=AutoTokenizer.from_pretrained('BAAI/bge-m3')
    model=AutoModel.from_pretrained('BAAI/bge-m3').to(device).eval()
    def encode(values,limit):
        unique=list(dict.fromkeys(values)); lookup={v:i for i,v in enumerate(unique)}
        if any(len(tokenizer.encode(v,truncation=False))>limit for v in unique):
            raise ValueError('Unexpected synthetic probe truncation')
        em=enc['encode_texts'](model,tokenizer,unique,limit,device,1)
        return {v:em[i] for v,i in lookup.items()}
    print('Encoding fixed actions and role-ablated contexts...',flush=True)
    action_map=encode(actions,512); a=np.stack([action_map[v] for v in actions])
    context_map=encode([v for h in variant.values() for v in h],1024)
    del model
    if device=='mps': torch.mps.empty_cache()
    tf=base['vectorizer'](); xt=tf.fit_transform(texts)
    xtrain=hstack([xt,csr_matrix(dense)],format='csr',dtype=np.float32)
    clf=base['binary_model']().fit(xtrain,(~y[:,no_idx]).astype(int))
    sparse={k:tf.transform([base['action_emphasized'](h,b) for h,b in zip(v,actions)]) for k,v in variant.items()}
    sem={k:csr_matrix(normalize(np.concatenate([a,np.stack([context_map[h] for h in v])],axis=1)).astype(np.float32)) for k,v in variant.items()}
    rows=[]
    for mode,(lex,ctx) in MODES.items():
        x=hstack([sparse[lex],sem[ctx]],format='csr',dtype=np.float32)
        scores=clf.predict_proba(x)[:,1]; logits=clf.decision_function(x)
        if mode=='full':
            expected=saved.gate_score.to_numpy(); err=float(np.max(np.abs(scores-expected)))
            print(f'Full input reproduction max score difference={err:.8g}',flush=True)
            if err>1e-4 or not np.array_equal(scores>=.6,expected>=.6):
                raise ValueError('Original probe scores failed reproduction')
        for i,r in enumerate(probes.to_dict('records')):
            rows.append(dict(**r,mode=mode,lexical_history=variant[lex][i],semantic_history=variant[ctx][i],
                             gate_score=float(scores[i]),gate_logit=float(logits[i]),gate_open=bool(scores[i]>=.6)))
    pred=pd.DataFrame(rows); pairs=pairs_for(pred)
    directional=pairs[pairs.directional].copy(); directional['passed']=directional.passed.astype(bool)
    invariant=pairs[((pairs['mode']=='no_user_both') & pairs.directional) | ((pairs['mode'].isin(['no_observation_both','request_only_both'])) & ~pairs.directional)]
    if not np.allclose(invariant.delta,0,atol=1e-7,rtol=0):
        raise ValueError('Identical-input invariance failed')
    summary=directional.groupby(['mode','test','source'],sort=False).agg(n=('passed','size'),passed=('passed','sum'),mean_delta=('delta','mean'),mean_logit_delta=('logit_delta','mean')).reset_index()
    source_summary=pairs[~pairs.directional].groupby(['mode','source'],sort=False).agg(n=('delta','size'),mean_delta=('delta','mean'),mean_abs_delta=('delta',lambda x: np.abs(x).mean())).reset_index()
    gate_summary=pred.groupby(['mode','condition'],sort=False).gate_open.agg(['sum','size']).reset_index()
    for name,frame in [('predictions',pred),('pairs',pairs),('directional_summary',summary),('source_summary',source_summary),('gate_counts',gate_summary)]:
        frame.to_csv(RESULTS/f'{PREFIX}_{name}.csv',index=False)
    (RESULTS/f'{PREFIX}_config.json').write_text(json.dumps(dict(experiment=27, modes=MODES, gate_threshold=.6,train_size=len(df),probes=len(probes),warning='Fixed full-train gate. Synthetic probes reused for diagnosis. Masked inputs may be out of distribution. No dev labels or tuning.'),indent=2))
    print('\n====== ROLE ABLATION DIRECTIONAL RESULTS ======\n'+summary.round(5).to_string(index=False))
    print('\n====== EMBEDDED INSTRUCTION SENSITIVITY (DESCRIPTIVE) ======\n'+source_summary.round(5).to_string(index=False))
    print('\n====== GATE ACCEPTANCE COUNTS ======\n'+gate_summary.to_string(index=False))
    print('Saved six reports. Invariance controls passed. Diagnostic only: removal can create unrealistic inputs.')

if __name__=='__main__': main()
