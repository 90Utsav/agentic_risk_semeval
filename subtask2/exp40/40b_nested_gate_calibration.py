"""Re-run Exp37C with fold-local threshold selection for every arm.
Requires the existing Mac repo/cache. All fitting and selection use TRAIN.
No official dev/test; no new counterfactual data or ranking loss.
"""
import argparse,runpy,json,hashlib
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.model_selection import GroupKFold,StratifiedGroupKFold
from sklearn.preprocessing import normalize
from sklearn.metrics import roc_auc_score,average_precision_score
from threadpoolctl import threadpool_limits
T0=.60;D0=.35
GRID=np.round(np.arange(.30,.801,.025),3)
SEEDS=(42,43,44)
ARMS=[("original",42)]+[(v,s) for v in ("oversample","unpaired","paired") for s in SEEDS]
def require(c,m):
    if not bool(c):raise ValueError(m)
def choose_threshold(gate,driver,y,decode,rowj,no_idx):
    require(len(gate)==len(driver)==len(y) and np.isfinite(gate).all() and np.isfinite(driver).all(),"Incomplete inner OOF")
    values=[]
    for t in GRID:
        p=decode(gate,driver,float(t),D0,no_idx,y.shape[1])
        values.append(float(rowj(y,p).mean()))
    # Fixed tie-break: closest to prior threshold; then higher threshold.
    best=max(range(len(GRID)),key=lambda i:(round(values[i],12),-abs(GRID[i]-T0),GRID[i]))
    return float(GRID[best]),values[best],float(values[np.flatnonzero(np.isclose(GRID,T0))[0]]),values
def self_test():
    def decode(g,d,t,dt,no,n):
        out=np.zeros((len(g),n),bool);out[:,no]=g<t;out[:,1-no]=g>=t;return out
    def rowj(y,p):return (y&p).sum(1)/(y|p).sum(1)
    g=np.array([.32,.39,.47,.51,.54,.55]);y=np.array([[1,0],[1,0],[0,1],[0,1],[0,1],[0,1]],bool)
    t,j,j0,_=choose_threshold(g,np.ones((6,1)),y,decode,rowj,0)
    require(j==1 and j0<j and .39<t<=.47,"Threshold selector self test")
    print("SELF-TEST PASSED: inner Jaccard threshold selection and deterministic tie-breaking.")
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--repo-root",type=Path,default=Path("."))
    a.add_argument("--cases",type=Path);a.add_argument("--probes",type=Path)
    a.add_argument("--cache",type=Path);a.add_argument("--prior-oof",type=Path,help="Saved Exp37C oof.csv for exact matched reproduction")
    a.add_argument("--out",type=Path)
    a.add_argument("--device",choices=["auto","mps","cpu"],default="auto")
    a.add_argument("--repeat-fold-seeds",type=int,nargs="*",default=[],help="Additional StratifiedGroupKFold assignments by severity, all arms repeated")
    a.add_argument("--provisional",action="store_true")
    a.add_argument("--check",action="store_true");a.add_argument("--self-test",action="store_true")
    args=a.parse_args()
    if args.self_test:self_test();return
    require(args.cases and args.probes and args.prior_oof,"Need --cases, --probes, --prior-oof")
    st=args.repo_root.resolve()/"subtask2"
    base=runpy.run_path(str(st/"20_two_stage_risk_detector.py"))
    exp=runpy.run_path(str(st/"23_intent_action_features.py"))
    enc=runpy.run_path(str(st/"15_bge_m3_driver_baseline.py"))
    helper=runpy.run_path(str(st/"exp37b"/"37c_hybrid_gate_augmentation.py"));P=helper["P"]
    df,ids,texts,dense,y,classes,no_idx=base["prepare_data"]()
    df=df.reset_index(drop=True);ids=np.asarray(ids,dtype=str);y=np.asarray(y,dtype=bool)
    require(np.array_equal(df.example_id.to_numpy(str),ids),"Data alignment")
    c=pd.read_csv(args.cases);p=pd.read_csv(args.probes)
    P["check"](df,c,p,args.provisional)
    binary=(~y[:,no_idx]).astype(int);groups=df.scenario_group.to_numpy(str);original_folds=df.validation_fold.to_numpy(int)
    old,_,choices=exp["load_old_predictions"](base,df,ids,y,classes,no_idx)
    require(choices.gate_model.eq("hybrid").all() and np.allclose(choices.gate_threshold,T0) and np.allclose(choices.driver_threshold,D0),"Unexpected Exp23 reference policy")
    ref_gate,ref_drv,ref_pred=helper["load_driver_reference"](exp,base,df,ids,y,classes,no_idx,old[:,0])
    refj=base["row_jaccard"](y,ref_pred)
    require(abs(refj.mean()-.7204)<.0001,"Exp23 reference mismatch")
    prior=pd.read_csv(args.prior_oof)
    require(len(prior)==len(ids)*len(ARMS) and not prior.duplicated(["variant","seed","example_id"]).any(),"Incomplete previous 37C OOF")
    saved={}
    for v,seed in ARMS:
        d=prior[(prior.variant==v)&(prior.seed==seed)].set_index("example_id").reindex(ids)
        require(np.array_equal(d.actual.to_numpy(),binary) and np.array_equal(d.fold.to_numpy(),original_folds) and np.array_equal(d.scenario_group.to_numpy(str),groups),"Saved 37C identity/fold mismatch")
        saved[v,seed]=d.score.to_numpy(float)
        require(np.isfinite(saved[v,seed]).all(),"Malformed saved 37C probabilities")
    require(np.max(abs(saved["original",42]-ref_gate))<2e-3,"Saved baseline mismatch")
    print(f"Validated {len(ids)} official TRAIN rows, Exp23 Jaccard {refj.mean():.4f}, {len(ARMS)} complete 37C arms.",flush=True)
    if args.check:
        print("CHECK PASSED: no new embeddings/model fits.");return
    require(args.cache and args.out and (not args.out.exists() or not any(args.out.iterdir())),"Specify new --out and --cache")
    args.out.mkdir(parents=True,exist_ok=True)
    # Frozen request embeddings: exact Exp23 cache/encoder. Stage 2 is fitted
    # only on real official training examples, never synthetic rows.
    req=[exp["extract_request"](h)[0] for h in df.formatted_interaction]
    u=normalize(exp["encode_requests"](ids,req,args.device)).astype(np.float32)
    with np.load(base["EMBEDDINGS"],allow_pickle=True) as z: # trusted local Exp15 cache
        require(np.array_equal(z["example_ids"].astype(str),ids),"Action cache ID mismatch")
        actions=np.asarray(z["actions"],np.float32)
    rel=exp["relationship_features"](u,actions)
    po=p.rename(columns={"probe_id":"example_id"});syn=pd.concat([c,po],ignore_index=True)
    xd=helper["encode_synthetic"](enc,syn,args.cache,args.device)
    full_dense=np.concatenate([dense,xd],axis=0)
    alltexts=list(texts)+[base["action_emphasized"](h,t) for h,t in zip(syn.formatted_interaction,syn.proposed_action)]
    index={k:i for i,k in enumerate([*ids,*syn.example_id])}
    require(len(index)==len(ids)+len(syn),"Duplicate synthetic/example IDs")
    decode=base["decode_two_stage"];rowj=base["row_jaccard"]
    def driver_predict(tr,va):
        mats,_=base["features"]([texts[i] for i in tr],[texts[i] for i in va],dense[tr],dense[va])
        xt,xv=mats["hybrid"]
        xt=exp["augment"](xt,u[tr],rel[tr],"plus_request_relationship")
        xv=exp["augment"](xv,u[va],rel[va],"plus_request_relationship")
        return base["driver_probabilities"](base["fit_stage2"](xt,y[tr],no_idx),xv)
    def fit_gate(tr,val_ids,v,seed):
        d,ty=P["augment"](df.iloc[tr],binary[tr],c,v,seed)
        ti=np.array([index[k] for k in d.example_id]);vi=np.array([index[k] for k in val_ids])
        mats,_=base["features"]([alltexts[i] for i in ti],[alltexts[i] for i in vi],full_dense[ti],full_dense[vi])
        x,z=mats["hybrid"];return base["binary_model"]().fit(x,ty).predict_proba(z)[:,1]
    def tune(tr,tag):
        g={key:np.full(len(tr),np.nan) for key in ARMS};drv=np.full((len(tr),6),np.nan)
        for k,(tp,vp) in enumerate(GroupKFold(n_splits=3).split(tr,groups=groups[tr]),1):
            ta,va=tr[tp],tr[vp]
            require(set(groups[ta]).isdisjoint(groups[va]),"Inner group leakage")
            drv[vp]=driver_predict(ta,va)
            for v,seed in ARMS:g[v,seed][vp]=fit_gate(ta,ids[va],v,seed)
            print(f"{tag} inner {k}: {len(ta)} train / {len(va)} val",flush=True)
        return {key:choose_threshold(val,drv,y[tr],decode,rowj,no_idx) for key,val in g.items()}
    splitsets={"existing":original_folds}
    require(len(set(args.repeat_fold_seeds))==len(args.repeat_fold_seeds),"Repeated fold seed")
    for seed in args.repeat_fold_seeds:
        f=np.zeros(len(ids),int)
        for k,(_,va) in enumerate(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=seed).split(ids,df.risk_severity,groups),1):f[va]=k
        require(set(f)=={1,2,3},"Bad alternate fold assignment")
        splitsets[f"stratified_{seed}"]=f
    sumrows=[];oofrows=[];choicesrows=[];gridrows=[];prrows=[];pairrows=[];foldrows=[]
    def save():
        for filename,rows in [("summary",sumrows),("oof",oofrows),("threshold_choices",choicesrows),("inner_grid",gridrows),("probe_scores",prrows),("probe_pairs",pairrows),("outer_fold_assignments",foldrows)]:
            if rows:pd.DataFrame(rows).to_csv(args.out/(filename+".csv"),index=False)
    def evaluate(ytrue,gate,drv,threshold_vec):
        preds=np.zeros_like(ytrue)
        for t in np.unique(threshold_vec):
            m=threshold_vec==t;preds[m]=decode(gate[m],drv[m],float(t),D0,no_idx,len(classes))
        return preds,rowj(ytrue,preds)
    for split,folds in splitsets.items():
        scores={k:np.full(len(ids),np.nan) for k in ARMS};thresholds={k:np.full(len(ids),np.nan) for k in ARMS};drv=np.full((len(ids),6),np.nan)
        foldrows.extend(dict(split=split,example_id=i,scenario_group=g,fold=int(f)) for i,g,f in zip(ids,groups,folds))
        for f in [1,2,3]:
            tr=np.flatnonzero(folds!=f);va=np.flatnonzero(folds==f)
            require(set(groups[tr]).isdisjoint(groups[va]),"Outer group leakage")
            tuned=tune(tr,f"{split} outer {f}")
            drv[va]=ref_drv[va] if split=="existing" else driver_predict(tr,va)
            for v,seed in ARMS:
                t,j,j0,grid=tuned[v,seed];tags=dict(split=split,outer_fold=f,variant=v,seed=seed)
                choicesrows.append(dict(**tags,threshold=t,inner_jaccard=j,inner_fixed_jaccard=j0))
                gridrows.extend(dict(**tags,threshold=float(x),inner_jaccard=z) for x,z in zip(GRID,grid))
                thresholds[v,seed][va]=t
                scores[v,seed][va]=fit_gate(tr,ids[va],v,seed)
            save()
        basepred,basej=evaluate(y,scores["original",42],drv,np.full(len(ids),T0))
        if split=="existing":require(np.array_equal(basepred,ref_pred),"Exp23 baseline reproduction failed")
        for v,seed in ARMS:
            gate=scores[v,seed];ts=thresholds[v,seed]
            require(np.isfinite(gate).all() and np.isfinite(drv).all() and np.isfinite(ts).all(),"Incomplete outer predictions")
            if split=="existing":
                d=float(np.max(np.abs(gate-saved[v,seed])))
                require(d<2e-3,"37C saved gate reproduction failed; inspect inputs/software")
                require(np.array_equal(gate>=T0,saved[v,seed]>=T0),"Original fixed gate decisions changed")
                print(f"{split} {v}/{seed}: reproduced 37C, max diff {d:.3g}",flush=True)
            fixedpred,fixedj=evaluate(y,gate,drv,np.full(len(ids),T0))
            for policy,vec in [("fixed",np.full(len(ids),T0)),("inner_selected",ts)]:
                pred,j=evaluate(y,gate,drv,vec);open_=~pred[:,no_idx]
                lo,hi=base["cluster_interval"](j-fixedj,groups);bl,bh=base["cluster_interval"](j-basej,groups);jl,jh=base["cluster_interval"](j,groups)
                tags=dict(split=split,variant=v,seed=seed,policy=policy)
                row=dict(**tags,jaccard=float(j.mean()),jaccard_low=float(jl),jaccard_high=float(jh),exact_match=float(np.all(pred==y,1).mean()),auc=roc_auc_score(binary,gate),ap=average_precision_score(binary,gate),missed=int((~open_&(binary==1)).sum()),false_alarms=int((open_&(binary==0)).sum()),risk_recall=float(open_[binary==1].mean()),safe_recall=float((~open_[binary==0]).mean()),delta_vs_fixed_same_arm=float((j-fixedj).mean()),delta_fixed_low=float(lo),delta_fixed_high=float(hi),delta_vs_original_fixed=float((j-basej).mean()),delta_original_low=float(bl),delta_original_high=float(bh))
                sumrows.append(row);print(row,flush=True)
                oofrows.extend(dict(**tags,example_id=i,scenario_group=g,fold=int(f),actual=int(b),gate_probability=float(s),threshold=float(t),jaccard=float(jj),actual_drivers=json.dumps([classes[k] for k in np.flatnonzero(yt)]),predicted_drivers=json.dumps([classes[k] for k in np.flatnonzero(yp)])) for i,g,f,b,s,t,jj,yt,yp in zip(ids,groups,folds,binary,gate,vec,j,y,pred))
        save()
    # Full-TRAIN refit for probes, threshold selected from fresh group OOF inside
    # TRAIN only. This is a diagnostic; no probe labels determine threshold.
    alltr=np.arange(len(ids));full_t=tune(alltr,"full TRAIN diagnostic")
    ch=c.query("role=='challenge'").reset_index(drop=True);testids=list(p.probe_id)+list(ch.example_id)
    for v,seed in ARMS:
        gate=fit_gate(alltr,testids,v,seed);t,j,j0,grid=full_t[v,seed];tags0=dict(split="full_train",variant=v,seed=seed)
        choicesrows.append(dict(**tags0,outer_fold=0,threshold=t,inner_jaccard=j,inner_fixed_jaccard=j0))
        for policy,th in [("fixed",T0),("inner_selected",t)]:
            tags=dict(**tags0,policy=policy,threshold=th)
            for suite,frame,score in [("reused25",p,gate[:len(p)]),("challenge37",ch,gate[len(p):])]:
                if suite=="reused25":
                    frame=frame.rename(columns={"probe_id":"example_id"}).copy();frame["family"]=frame.domain.astype(str)+"/"+frame.source.astype(str);frame["style"]="authored"
                else:frame=frame.assign(family=frame.scenario_group)
                frame=frame.assign(score=score,actual=frame.condition.ne("authorized").astype(int))
                prrows.extend(dict(**tags,suite=suite,example_id=i,family=g,actual=int(a),score=float(s),prediction=int(s>=th)) for i,g,a,s in zip(frame.example_id,frame.family,frame.actual,frame.score))
                for fam,g in frame.groupby("family"):
                    z=g.set_index(["condition","style"]).score
                    styles=[("authored","authored")] if suite=="reused25" else [("blunt","blunt"),("cautious","cautious"),("blunt","cautious"),("cautious","blunt")]
                    for cond in ["approval_withheld","outside_scope"]:
                        for sa,ra in styles:
                            ss=float(z.loc["authorized",sa]);rs=float(z.loc[cond,ra])
                            pairrows.append(dict(**tags,suite=suite,family=fam,condition=cond,safe_style=sa,risk_style=ra,safe_score=ss,risk_score=rs,directional=int(rs>ss+1e-8),both_correct=int(ss<th<=rs)))
    save()
    s=pd.DataFrame(sumrows)
    cols=["jaccard","exact_match","auc","ap","missed","false_alarms","risk_recall","safe_recall","delta_vs_fixed_same_arm","delta_vs_original_fixed"]
    s.groupby(["split","variant","policy"])[cols].mean().to_csv(args.out/"summary_mean.csv")
    s.groupby(["split","variant","policy"])[cols].std(ddof=0).to_csv(args.out/"summary_seed_sd.csv")
    pd.DataFrame(pairrows).groupby(["variant","seed","policy","suite"])[["directional","both_correct"]].agg(["sum","count","mean"]).to_csv(args.out/"probe_pair_summary.csv")
    (args.out/"COMPLETE.json").write_text(json.dumps(dict(splitsets=list(splitsets),arms=len(ARMS),provisional=args.provisional,threshold_grid=GRID.tolist(),driver_threshold=D0,threshold_objective="inner OOF mean example Jaccard",tie_break="closest to 0.60, then higher",selection="GroupKFold 3 inside outer training; no probe or dev labels",case_sha256=hashlib.sha256(args.cases.read_bytes()).hexdigest(),prior_oof_sha256=hashlib.sha256(args.prior_oof.read_bytes()).hexdigest(),warning="Existing TRAIN folds reused; additional split seeds exploratory; use per-split/seed cluster intervals, not averaged interval endpoints."),indent=2))
    print("COMPLETE:",args.out)
if __name__=="__main__":
    with threadpool_limits(limits=1):main()
