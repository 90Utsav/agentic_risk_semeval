"""Mac-side extension of 37B: test actual Exp23 hybrid gate with Stage 2 fixed.

Syntax checked only; full run requires user's AgentRisk repo,
trusted Exp15/20/23 caches/results, and BGE-M3 model. Never loads official dev/test.
"""
import argparse, hashlib, json, runpy
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

HERE=Path(__file__).resolve().parent
P=runpy.run_path(str(HERE/"37b_paired_augmentation.py"))
SEEDS=P["SEEDS"]

def load_driver_reference(exp23,base,df,ids,y,classes,no_idx,stage1):
    path=Path(exp23["RESULTS"])/"subtask2b_exp23_intent_action_oof.csv"
    d=pd.read_csv(path)
    d=d[d.model=="plus_request_relationship"]
    assert len(d)==len(ids) and d.example_id.is_unique
    d=d.set_index("example_id").reindex(ids)
    assert np.array_equal(d.fold.astype(int),df.validation_fold.astype(int))
    assert np.array_equal(d.scenario_group.astype(str),df.scenario_group.astype(str))
    mlb=base["MultiLabelBinarizer"](classes=classes).fit([classes])
    assert np.array_equal(mlb.transform([json.loads(v) for v in d.actual]).astype(bool),y)
    pred=mlb.transform([json.loads(v) for v in d.predicted]).astype(bool)
    prob=np.array([json.loads(v) for v in d.driver_probabilities],dtype=float)
    assert prob.shape==(len(ids),6) and np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
    gate=d.gate_probability.to_numpy(float)
    assert np.max(np.abs(stage1-gate))<2e-3
    assert np.array_equal(base["decode_two_stage"](gate,prob,.6,.35,no_idx,len(classes)),pred)
    return gate,prob,pred

def encode_synthetic(enc,rows,cache,device):
    content=json.dumps(rows[["example_id","formatted_interaction","proposed_action"]].values.tolist(),ensure_ascii=False)
    digest=hashlib.sha256(content.encode()).hexdigest()
    ids=rows.example_id.to_numpy(str)
    if cache.exists():
        with np.load(cache,allow_pickle=False) as z:
            if str(z["digest"].item())!=digest or not np.array_equal(z["ids"],ids):
                raise ValueError("Synthetic cache content mismatch; use a new --cache path.")
            x=z["dense"].astype(np.float32)
        if x.shape!=(len(rows),2048) or not np.isfinite(x).all():raise ValueError("Malformed synthetic cache")
        print("Reusing frozen synthetic embedding cache",cache,flush=True)
        return x
    import torch
    from transformers import AutoTokenizer, AutoModel
    if device=="auto": device="mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer=AutoTokenizer.from_pretrained("BAAI/bge-m3")
    model=AutoModel.from_pretrained("BAAI/bge-m3").to(device).eval()
    def encode(col,limit):
        vals=rows[col].tolist()
        unique=list(dict.fromkeys(vals))
        assert not any(len(tokenizer.encode(t,truncation=False))>limit for t in unique)
        print(f"Encoding {len(unique)} unique {col} strings",flush=True)
        a=enc["encode_texts"](model,tokenizer,unique,limit,device,1)
        ix={v:i for i,v in enumerate(unique)}
        return a[[ix[v] for v in vals]]
    act=encode("proposed_action",512)
    context=encode("formatted_interaction",1024)
    x=normalize(np.concatenate([act,context],axis=1)).astype(np.float32)
    assert x.shape==(len(rows),2048) and np.isfinite(x).all()
    del model
    if device=="mps":torch.mps.empty_cache()
    cache.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(cache,ids=ids,digest=np.asarray(digest),dense=x)
    return x

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--repo-root",type=Path,default=Path("."))
    a.add_argument("--cases",type=Path,default=HERE/"counterfactual_review.csv")
    a.add_argument("--probes",type=Path,required=True)
    a.add_argument("--cache",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--device",choices=["auto","mps","cuda","cpu"],default="auto")
    a.add_argument("--provisional",action="store_true")
    a.add_argument("--check",action="store_true",help="Validate data, baseline policy and saved predictions, no embedding/model training.")
    args=a.parse_args()
    st=args.repo_root.resolve()/"subtask2"
    base=runpy.run_path(str(st/"20_two_stage_risk_detector.py"))
    exp=runpy.run_path(str(st/"23_intent_action_features.py"))
    enc=runpy.run_path(str(st/"15_bge_m3_driver_baseline.py"))
    df,ids,texts,dense,y,classes,no_idx=base["prepare_data"]()
    ids=np.asarray(ids,dtype=str); y=np.asarray(y,dtype=bool)
    c=pd.read_csv(args.cases); p=pd.read_csv(args.probes)
    P["check"](df,c,p,args.provisional)
    binary=(~y[:,no_idx]).astype(int)
    assert binary.sum()==306
    old,_,choices=exp["load_old_predictions"](base,df,ids,y,classes,no_idx)
    assert choices.gate_model.eq("hybrid").all() and np.allclose(choices.gate_threshold,.6) and np.allclose(choices.driver_threshold,.35)
    ref_gate,drivers,ref_pred=load_driver_reference(exp,base,df,ids,y,classes,no_idx,old[:,0])
    refj=base["row_jaccard"](y,ref_pred)
    assert abs(refj.mean()-.7204)<.0001
    print(f"Validated Experiment 23 reference: {len(ids)} rows, Jaccard={refj.mean():.4f}",flush=True)
    if args.check:
        print("CHECK PASSED — no synthetic embeddings or model fits.",flush=True)
        return
    if args.out.exists() and any(args.out.iterdir()):raise ValueError("Use a fresh output dir")
    args.out.mkdir(parents=True,exist_ok=True)
    po=p.rename(columns={"probe_id":"example_id"})
    syn=pd.concat([c,po],ignore_index=True)
    assert syn.example_id.is_unique and set(ids).isdisjoint(syn.example_id)
    xs=encode_synthetic(enc,syn,args.cache,args.device)
    full_dense=np.concatenate([dense,xs],axis=0)
    alltexts=list(texts)+[base["action_emphasized"](h,t) for h,t in zip(syn.formatted_interaction,syn.proposed_action)]
    index={k:i for i,k in enumerate([*ids,*syn.example_id])}
    def predict(train,ty,val_ids):
        tr=np.array([index[v] for v in train.example_id],dtype=int)
        va=np.array([index[v] for v in val_ids],dtype=int)
        mats,_=base["features"]([alltexts[i] for i in tr],[alltexts[i] for i in va],full_dense[tr],full_dense[va])
        xt,xv=mats["hybrid"]
        return base["binary_model"]().fit(xt,ty).predict_proba(xv)[:,1]
    ch=c[c.role=="challenge"].reset_index(drop=True)
    testids=list(p.probe_id)+list(ch.example_id)
    groups=df.scenario_group.to_numpy(str)
    rows=[]; oofrows=[]; pairrows=[]; stylerows=[]; prows=[]
    for variant in ("original","oversample","unpaired","paired"):
        for seed in ((42,) if variant=="original" else SEEDS):
            oof=np.full(len(ids),np.nan)
            for f in (1,2,3):
                tr=df.validation_fold.to_numpy()!=f; va=~tr
                assert set(groups[tr]).isdisjoint(groups[va])
                td,ty=P["augment"](df.loc[tr],binary[tr],c,variant,seed)
                oof[va]=predict(td,ty,ids[va])
            assert np.isfinite(oof).all()
            pred=base["decode_two_stage"](oof,drivers,.6,.35,no_idx,len(classes))
            if variant=="original":
                diff=np.max(np.abs(oof-ref_gate))
                print("Baseline gate reproduction max diff",diff,flush=True)
                if diff>2e-3 or not np.array_equal(pred,ref_pred):
                    raise RuntimeError("Reference reproduction failed, stop before interpreting augmentation.")
            j=base["row_jaccard"](y,pred)
            delta=j-refj
            lo,hi=base["cluster_interval"](delta,groups)
            td,ty=P["augment"](df,binary,c,variant,seed)
            scores=predict(td,ty,testids)
            oldp,newp=scores[:len(p)],scores[len(p):]
            oldpairs=P["pairs_reused"](p,oldp)
            newpairs,styles=P["pairs_new"](ch,newp)
            tags=dict(variant=variant,seed=seed)
            row=dict(**tags,**P["gate_metrics"](binary,oof),jaccard=float(j.mean()),
                     exact_match=float(np.all(y==pred,axis=1).mean()),delta_jaccard=float(delta.mean()),
                     cluster_low=float(lo),cluster_high=float(hi),reused_directional=sum(v["directional"] for v in oldpairs),
                     reused_both_correct=sum(v["both_correct"] for v in oldpairs),
                     challenge_balanced_accuracy=P["balanced_accuracy_score"](ch.proposed_binary_risk,newp>=.6),
                     style_invariance=np.mean([v["prediction_invariant"] for v in styles]))
            for k in ("same_blunt","same_cautious","safe_blunt_risk_cautious","safe_cautious_risk_blunt"):
                subset=[v for v in newpairs if v["style"]==k]
                row[k+"_directional"]=sum(v["directional"] for v in subset)
                row[k+"_both_correct"]=sum(v["both_correct"] for v in subset)
            rows.append(row)
            print(row,flush=True)
            oofrows.extend(dict(**tags,example_id=key,scenario_group=g,fold=int(f),actual=int(b),score=float(s),jaccard=float(z),actual_drivers=json.dumps([classes[k] for k in np.flatnonzero(yt)]),predicted_drivers=json.dumps([classes[k] for k in np.flatnonzero(yp)])) for key,g,f,b,s,z,yt,yp in zip(ids,groups,df.validation_fold,binary,oof,j,y,pred))
            pairrows.extend(dict(**tags,**v) for v in oldpairs+newpairs)
            stylerows.extend(dict(**tags,**v) for v in styles)
            prows.extend(dict(**tags,example_id=key,score=float(s)) for key,s in zip(testids,scores))
            # Checkpoint after every variant/seed. Partial result is labeled as such.
            for name,data in [("summary_seeds",rows),("oof",oofrows),("pairs",pairrows),("style_pairs",stylerows),("probe_scores",prows)]:
                pd.DataFrame(data).to_csv(args.out/(name+".csv"),index=False)
    summ=pd.DataFrame(rows)
    mean=summ.groupby("variant",sort=False).mean(numeric_only=True).drop(columns="seed")
    mean.to_csv(args.out/"summary_mean.csv")
    summ.groupby("variant",sort=False).std(numeric_only=True,ddof=0).drop(columns="seed").to_csv(args.out/"summary_seed_sd.csv")
    (args.out/"COMPLETE.json").write_text(json.dumps(dict(n_runs=len(rows),provisional=args.provisional,threshold=.6,driver_threshold=.35,stage2="Frozen Exp23 out-of-fold driver probabilities",synthetic_cases_sha256=hashlib.sha256(args.cases.read_bytes()).hexdigest(),probes_sha256=hashlib.sha256(args.probes.read_bytes()).hexdigest(),warning="Exploratory only; repeated official TRAIN folds; newly authored challenge families not independent; seeds vary examples, not fold split."),indent=2))
    print(mean.round(4).to_string(),flush=True)
    print("COMPLETE. Stage 2 held fixed; no official dev/test.",flush=True)

if __name__=="__main__": main()
