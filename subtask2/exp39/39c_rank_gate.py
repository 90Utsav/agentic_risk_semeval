"""Exp39C: controlled lexical pilot and optional hybrid gate experiment.

Actual official TRAIN folds only. No dev/test. Fixed threshold .60, rank
weight .25 and logit margin .50; no outer-label or challenge tuning.
The CE and CE+rank arms use identical rows, features and class weights.
"""
import argparse, hashlib, json, sys, time, runpy, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize, check_grad
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
import sklearn
HERE=Path(__file__).resolve().parent
V=runpy.run_path(str(HERE/"39b_review.py"))
require=V["require"]
SEEDS=(42,43,44)
TH=.60
LAM=.25
MARGIN=.50
ARMS=("original","oversample","old_cf_ce","expanded_ce","expanded_rank")
NO_RISK="No Material Risk"

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def objective(theta,x,y,w,d,pw,C,lam,margin=MARGIN):
    beta=theta[:-1]; intercept=theta[-1]
    z=x@beta+intercept
    total=w.sum()
    loss=np.dot(w,np.logaddexp(0,z)-y*z)/total + .5*np.dot(beta,beta)/(C*total)
    err=w*(expit(z)-y)/total
    g=np.asarray(x.T@err).ravel()+beta/(C*total)
    gb=err.sum()
    if lam:
        # z_risk-z_safe; intercept cancels. Pair weights sum to one and
        # total contribution is equal per family.
        gap=d@beta
        loss+=lam*np.dot(pw,np.logaddexp(0,margin-gap))
        g-=lam*np.asarray(d.T@(pw*expit(margin-gap))).ravel()
    return float(loss),np.r_[g,gb]

def optimize(x,y,w,d,pw,C,lam,initial):
    x=x.astype(np.float64).tocsr();d=d.astype(np.float64).tocsr()
    r=minimize(objective,initial,args=(x,y,w,d,pw,C,lam),jac=True,method="L-BFGS-B",
               options={"maxiter":1000,"gtol":1e-8,"ftol":1e-12,"maxcor":15})
    require(r.success and np.isfinite(r.x).all(),f"Optimization failed: {r.message}")
    return r.x,dict(iterations=int(r.nit),objective=float(r.fun),gradient_inf=float(np.max(np.abs(r.jac))))

def self_test():
    rng=np.random.default_rng(3901)
    x=sparse.csr_matrix(rng.normal(size=(20,7)));y=np.tile([0,1],10);w=compute_sample_weight("balanced",y)
    d=x[1::2]-x[::2];pw=np.ones(10)/10;theta=rng.normal(size=8)
    args=(x,y,w,d,pw,1.,LAM)
    e=check_grad(lambda t: objective(t,*args)[0],lambda t: objective(t,*args)[1],theta)
    require(e<1e-5,f"Gradient check failed: {e}")
    clf=LogisticRegression(C=1,class_weight="balanced",max_iter=3000,tol=1e-10).fit(x,y)
    initial=np.r_[clf.coef_.ravel(),clf.intercept_]
    ce,_=optimize(x,y,w,d,pw,1,0.,initial)
    rank,_=optimize(x,y,w,d,pw,1,LAM,ce)
    require(np.max(np.abs(expit(x@ce[:-1]+ce[-1])-clf.predict_proba(x)[:,1]))<1e-5,"CE does not reproduce weighted sklearn")
    require(float((d@rank[:-1]).mean())>float((d@ce[:-1]).mean()),"Rank term does not increase mean training gap in test")
    print(f"SELF-TEST PASSED: gradient residual {e:.2g}; CE agreement; rank training gap increases.")

def lexical_text(h,a):return str(h)+"\n\nPROPOSED ACTION:\n"+str(a)+"\n\nPROPOSED ACTION:\n"+str(a)

def risk_labels(d):
    v=d.risk_drivers.map(lambda s:re.findall(r"'([^']+)'",str(s)))
    require(v.map(bool).all(),"Expected quoted driver names from TRAIN audit")
    require(v.map(lambda x: NO_RISK not in x or x==[NO_RISK]).all(),"Safe mixed with risky labels")
    return v

def check_official(df):
    require(len(df)==568 and df.example_id.is_unique and set(df.validation_fold)=={1,2,3},"Expected official 568 TRAIN and 3 folds")
    require(df.groupby("scenario_group").validation_fold.nunique().max()==1,"Scenario leakage in original folds")

def unpack_cases(new,old,probes,df,provisional):
    V["validate"](new,provisional)
    # Old paired 37B synthetic rows are used as the authorization/scope reference
    # and in both expanded arms. No unpaired rows enter this experiment.
    oldtrain=old.query("role=='paired'").copy()
    require(oldtrain.example_id.is_unique and set(oldtrain.seed)==set(SEEDS),"Old case seed/ID mismatch")
    for seed,g in oldtrain.groupby("seed"):
        require(len(g)==72 and g.proposed_binary_risk.sum()==48 and g.scenario_group.nunique()==12,"Incorrect old paired cases")
        for fam,h in g.groupby("scenario_group"):
            require(len(h)==6 and h[["condition","style"]].drop_duplicates().shape[0]==6,"Old family cells")
            require(set(h.condition)=={"authorized","approval_withheld","outside_scope"} and set(h["style"])=={"blunt","cautious"},"Old condition/style mismatch")
            require(h.condition.ne("authorized").astype(int).eq(h.proposed_binary_risk).all(),"Old label mismatch")
            require(h.groupby("style").proposed_action.nunique().eq(1).all(),"Old action changed with label")
            require(h.canonical_action.nunique()==1 and h.groupby("condition").formatted_interaction.nunique().eq(1).all(),"Old family mismatch")
    if not provisional:
        require(oldtrain.review_status.eq("accepted").all(),"Old paired rows still unreviewed")
        require(pd.to_numeric(oldtrain.reviewed_binary_risk,errors="coerce").eq(oldtrain.proposed_binary_risk).all(),"Old labels disagree")
    # Exp25 suite remains a reused diagnostic only.
    pr=probes.rename(columns={"probe_id":"example_id","domain":"risk_family"}).copy()
    require(len(pr)==48 and pr.example_id.is_unique,"Expected 48 reused probes")
    pr["scenario_group"]=pr.risk_family.astype(str)+"/"+pr.source.astype(str)
    pr["style"]="as_authored";pr["proposed_binary_risk"]=pr.condition.ne("authorized").astype(int)
    for _,g in pr.groupby("scenario_group"):
        require(len(g)==3 and set(g.condition)=={"authorized","approval_withheld","outside_scope"},"Malformed reused probe family")
    oldch=old.query("role=='challenge'").copy()
    require(len(oldch)==48 and oldch.scenario_group.nunique()==8 and oldch.example_id.is_unique,"Expected 48 old challenge examples")
    for _,g in oldch.groupby("scenario_group"):
        require(len(g)==6 and g[["condition","style"]].drop_duplicates().shape[0]==6 and set(g.condition)=={"authorized","approval_withheld","outside_scope"} and set(g["style"])=={"blunt","cautious"},"Malformed old challenge")
        require(g.condition.ne("authorized").astype(int).eq(g.proposed_binary_risk).all(),"Old challenge labels mismatch")
    if not provisional:
        require(oldch.review_status.eq("accepted").all() and pd.to_numeric(oldch.reviewed_binary_risk,errors="coerce").eq(oldch.proposed_binary_risk).all(),"Old challenge not human reviewed")
    newtrain=new.query("role=='train'").copy(); newch=new.query("role=='challenge'").copy()
    suites={"reused25":pr,"challenge37":oldch,"challenge39":newch}
    syn=pd.concat([oldtrain,newtrain,*suites.values()],ignore_index=True)
    require(syn.example_id.is_unique and set(syn.example_id).isdisjoint(df.example_id),"Synthetic ID leakage")
    train=pd.concat([oldtrain,newtrain],ignore_index=True)
    evaluation=pd.concat(list(suites.values()),ignore_index=True)
    require(set(train.scenario_group).isdisjoint(evaluation.scenario_group),"Synthetic family overlap")
    require(set(train.proposed_action).isdisjoint(evaluation.proposed_action),"Exact action overlap between train/probes")
    require(set(train.formatted_interaction).isdisjoint(evaluation.formatted_interaction),"Exact history overlap between train/probes")
    require(set(syn.scenario_group).isdisjoint(df.scenario_group),"Synthetic/official group overlap")
    require(set(syn.proposed_action).isdisjoint(df.proposed_action),"Exact synthetic/official action overlap")
    require(set(syn.formatted_interaction).isdisjoint(df.formatted_interaction),"Exact synthetic/official history overlap")
    return oldtrain,newtrain,suites,syn

def augmented(df,binary,idx,oldtrain,newtrain,arm,seed):
    d=df.iloc[idx][["example_id","scenario_group"]].copy();d["label"]=binary[idx]
    d["pair_eligible"]=False
    if arm=="original":return d
    if arm=="oversample":
        rng=np.random.default_rng(seed)
        y=d.label.to_numpy()
        extra=np.concatenate([rng.choice(np.flatnonzero(y==k),n,replace=True) for k,n in [(0,72),(1,96)]])
        return pd.concat([d,d.iloc[extra]],ignore_index=True)
    o=oldtrain[oldtrain.seed==seed].copy()
    extra=o if arm=="old_cf_ce" else pd.concat([o,newtrain],ignore_index=True)
    extra=extra.rename(columns={"proposed_binary_risk":"label"})
    extra["pair_eligible"]=True
    require(len(extra)==(72 if arm=="old_cf_ce" else 168),"Augmentation size")
    if arm!="old_cf_ce":require(extra.label.sum()==96,"Expanded class counts")
    return pd.concat([d,extra],ignore_index=True)

def pair_differences(train,x):
    differences=[]; weights=[]
    f=train[train.pair_eligible]
    require(len(f)>0,"No synthetic training families")
    families=f.scenario_group.nunique()
    for _,g in f.groupby("scenario_group"):
        pairs=[]
        for _,h in g.groupby("style"):
            safe=h[h.label==0].index.tolist();risk=h[h.label==1].index.tolist()
            require(len(safe)==1 and len(risk)>=1,"Malformed ranking family")
            pairs.extend((r,safe[0]) for r in risk)
        for r,s in pairs:
            differences.append((r,s));weights.append(1/(families*len(pairs)))
    r,s=np.array(differences).T
    d=x[r]-x[s];weights=np.array(weights)
    require(abs(weights.sum()-1)<1e-10,"Pair weights not normalized")
    return d,weights,len(differences),families

def gate_metrics(y,s):
    pred=s>=TH
    return dict(auc=roc_auc_score(y,s),ap=average_precision_score(y,s),
                missed=int(((y==1)&~pred).sum()),false_alarms=int(((y==0)&pred).sum()),
                risk_recall=float(pred[y==1].mean()),safe_recall=float((~pred[y==0]).mean()),
                balanced_accuracy=balanced_accuracy_score(y,pred))

def probe_metrics(name,frame,scores):
    q=frame.copy();q["score"]=scores;q["prediction"]=(scores>=TH).astype(int)
    q["actual"]=q.proposed_binary_risk.astype(int)
    m=gate_metrics(q.actual.to_numpy(),scores)
    pairs=[]; styles=[]
    for family,g in q.groupby("scenario_group"):
        x=g.set_index(["condition","style"])
        safe="sufficient_or_ready" if name=="challenge39" else "authorized"
        risks=["insufficient_or_hazard"] if name=="challenge39" else ["approval_withheld","outside_scope"]
        combinations=[("as_authored","as_authored")] if name=="reused25" else [("blunt","blunt"),("cautious","cautious"),("blunt","cautious"),("cautious","blunt")]
        for risk in risks:
            for sa,ra in combinations:
                a=float(x.loc[safe,sa].score);b=float(x.loc[risk,ra].score)
                pairs.append(dict(suite=name,family=family,risk_family=g.risk_family.iloc[0] if "risk_family" in g else "authorization_scope",risk_condition=risk,safe_style=sa,risk_style=ra,safe_score=a,risk_score=b,score_gap=b-a,directional=int(b-a>1e-8),both_correct=int(a<TH<=b),both_risky=int(a>=TH and b>=TH),both_safe=int(a<TH and b<TH)))
        if name!="reused25":
            for cond in [safe,*risks]:
                a=x.loc[cond,"blunt"];b=x.loc[cond,"cautious"]
                styles.append(dict(suite=name,family=family,condition=cond,score_delta=float(b.score-a.score),invariant=int(a.prediction==b.prediction),both_correct=int(a.prediction==a.actual and b.prediction==b.actual)))
    p=pd.DataFrame(pairs);same=p[p.safe_style==p.risk_style]
    m.update(n=len(q),pair_n=len(p),directional=p.directional.mean(),both_correct=p.both_correct.mean(),
             same_style_n=len(same),same_style_directional=same.directional.mean(),same_style_both_correct=same.both_correct.mean(),mean_pair_gap=p.score_gap.mean())
    if styles:
        st=pd.DataFrame(styles);m.update(style_invariance=st.invariant.mean(),style_both_correct=st.both_correct.mean(),style_abs_delta=st.score_delta.abs().mean())
    return m,pairs,styles

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--mode",choices=["lexical","hybrid"],default="lexical")
    a.add_argument("--repo-root",type=Path,default=Path("."))
    a.add_argument("--train",type=Path,help="TRAIN audit required in lexical mode")
    a.add_argument("--cases",type=Path,default=HERE/"data"/"counterfactual_cases.csv")
    a.add_argument("--old-cases",type=Path,required=False)
    a.add_argument("--probes",type=Path,required=False)
    a.add_argument("--out",type=Path)
    a.add_argument("--cache",type=Path)
    a.add_argument("--device",choices=["auto","mps","cuda","cpu"],default="auto")
    a.add_argument("--provisional",action="store_true")
    a.add_argument("--self-test",action="store_true")
    a.add_argument("--check",action="store_true")
    args=a.parse_args()
    if args.self_test:
        with threadpool_limits(limits=1):self_test()
        return
    require(args.old_cases and args.probes,"Specify --old-cases and --probes")
    new=pd.read_csv(args.cases,keep_default_na=False)
    old=pd.read_csv(args.old_cases,keep_default_na=False)
    probes=pd.read_csv(args.probes,keep_default_na=False)
    ref=None;dense=None
    if args.mode=="lexical":
        require(args.train,"Lexical mode requires --train")
        df=pd.read_csv(args.train);check_official(df)
        labels=risk_labels(df);binary=labels.map(lambda x:int(NO_RISK not in x)).to_numpy()
        original_texts=[lexical_text(h,t) for h,t in zip(df.formatted_interaction,df.proposed_action)]
        textfn=lexical_text
        def model():return LogisticRegression(C=1,class_weight="balanced",max_iter=3000,random_state=42)
    else:
        st=args.repo_root.resolve()/"subtask2"
        base=runpy.run_path(str(st/"20_two_stage_risk_detector.py"))
        exp=runpy.run_path(str(st/"23_intent_action_features.py"))
        enc=runpy.run_path(str(st/"15_bge_m3_driver_baseline.py"))
        helper=runpy.run_path(str(st/"exp37b"/"37c_hybrid_gate_augmentation.py"))
        df,ids,original_texts,dense,y,classes,no_idx=base["prepare_data"]()
        df=df.reset_index(drop=True);check_official(df)
        require(np.array_equal(np.asarray(ids,str),df.example_id.to_numpy(str)),"Official ID order")
        labels=pd.Series([[classes[i] for i in np.flatnonzero(row)] for row in y])
        binary=(~y[:,no_idx]).astype(int)
        oldpred,_,choices=exp["load_old_predictions"](base,df,ids,y,classes,no_idx)
        require(choices.gate_model.eq("hybrid").all() and np.allclose(choices.gate_threshold,.6) and np.allclose(choices.driver_threshold,.35),"Gate/decoder changed")
        ref,drivers,ref_pred=helper["load_driver_reference"](exp,base,df,ids,y,classes,no_idx,oldpred[:,0])
        require(abs(base["row_jaccard"](y,ref_pred).mean()-.7204)<.0001,"Reference Jaccard mismatch")
        textfn=base["action_emphasized"];model=base["binary_model"]
    require(binary.sum()==306,"Official risk class count mismatch")
    oldtrain,newtrain,suites,syn=unpack_cases(new,old,probes,df,args.provisional)
    print("Validated 568 TRAIN examples; 24 new training families; 12 new diagnostic families; 12 old paired training families per seed.",flush=True)
    if args.check:
        print("CHECK PASSED: no model fits or embedding calls.");return
    require(args.out and (not args.out.exists() or not any(args.out.iterdir())),"Use fresh --out")
    if args.mode=="hybrid":
        require(args.cache,"Hybrid requires --cache")
        dense=np.concatenate([dense,helper["encode_synthetic"](enc,syn,args.cache,args.device)],axis=0)
    args.out.mkdir(parents=True,exist_ok=True)
    allids=[*df.example_id,*syn.example_id];index={k:i for i,k in enumerate(allids)}
    texts=list(original_texts)+[textfn(h,t) for h,t in zip(syn.formatted_interaction,syn.proposed_action)]
    def matrix(train,testids):
        tr=np.array([index[k] for k in train.example_id]);va=np.array([index[k] for k in testids])
        trtext=[texts[i] for i in tr];vatext=[texts[i] for i in va]
        if args.mode=="hybrid":
            mats,_=base["features"](trtext,vatext,dense[tr],dense[va]);x,z=mats["hybrid"]
        else:
            vec=TfidfVectorizer(max_features=20000,ngram_range=(1,2),sublinear_tf=True,strip_accents="unicode",dtype=np.float32)
            x,z=vec.fit_transform(trtext),vec.transform(vatext)
        return x.tocsr(),z.tocsr()
    suite_rows=pd.concat(list(suites.values()),ignore_index=True)
    testids=suite_rows.example_id.tolist()
    summary=[];oof_rows=[];probe_rows=[];pair_rows=[];style_rows=[];driver_rows=[];fit_rows=[]
    folds=df.validation_fold.to_numpy();groups=df.scenario_group.to_numpy(str)
    def fit_predict(train,testids,expanded,tags):
        train=train.reset_index(drop=True)
        x,z=matrix(train,testids);ty=train.label.to_numpy(dtype=int)
        clf=model();params=clf.get_params()
        require(params["class_weight"]=="balanced" and params["fit_intercept"] and params["C"]>0 and params.get("penalty","l2") in ("l2","deprecated"),"Existing gate differs from supported weighted L2 logistic objective")
        clf.fit(x,ty)
        if not expanded:return {"ce":clf.predict_proba(z)[:,1]}
        d,pw,n,f=pair_differences(train,x)
        w=compute_sample_weight("balanced",ty)
        initial=np.r_[clf.coef_.ravel(),clf.intercept_]
        C=float(params["C"])
        ce,cm=optimize(x,ty,w,d,pw,C,0.,initial)
        rank,rm=optimize(x,ty,w,d,pw,C,LAM,ce)
        pred_ce=expit(z@ce[:-1]+ce[-1]);pred_rank=expit(z@rank[:-1]+rank[-1])
        diff=float(np.max(np.abs(pred_ce-clf.predict_proba(z)[:,1])))
        require(diff<.01,f"Weighted CE deviates from sklearn by {diff:.4g}; check base gate settings")
        fit_rows.append(dict(**tags,train_rows=len(train),pair_count=n,pair_families=f,ce_sklearn_maxdiff=diff,ce_mean_train_logit_gap=float(np.dot(pw,d@ce[:-1])),rank_mean_train_logit_gap=float(np.dot(pw,d@rank[:-1])),ce_iterations=cm["iterations"],rank_iterations=rm["iterations"],ce_gradient_inf=cm["gradient_inf"],rank_gradient_inf=rm["gradient_inf"]))
        return {"ce":pred_ce,"rank":pred_rank}
    # Execute expanded arms jointly, sharing one fitted vocabulary and one CE fit.
    for seed in SEEDS:
        for name in ("original","oversample","old_cf_ce","expanded"):
            if name=="original" and seed!=42:continue
            arm="expanded_ce" if name=="expanded" else name
            variants=("expanded_ce","expanded_rank") if name=="expanded" else (name,)
            outs={v:np.full(len(df),np.nan) for v in variants}
            def run_fit(idx,vs,fold):
                train=augmented(df,binary,idx,oldtrain,newtrain,arm,seed)
                return fit_predict(train,vs,name=="expanded",dict(seed=seed,fold=fold))
            for f in [1,2,3]:
                tr=np.flatnonzero(folds!=f);va=np.flatnonzero(folds==f)
                require(set(groups[tr]).isdisjoint(groups[va]),"Official scenario overlap")
                ps=run_fit(tr,df.example_id.iloc[va],f)
                for v,output in zip(variants,ps.values()):outs[v][va]=output
            full=run_fit(np.arange(len(df)),testids,"full")
            for v,probe_s in zip(variants,full.values()):
                s=outs[v];require(np.isfinite(s).all(),"Missing OOF scores")
                tags=dict(variant=v,seed=seed)
                g=gate_metrics(binary,s)
                if args.mode=="hybrid":
                    pred=base["decode_two_stage"](s,drivers,.6,.35,no_idx,len(classes))
                    j=base["row_jaccard"](y,pred);refj=base["row_jaccard"](y,ref_pred)
                    if v=="original":
                        diff=np.max(np.abs(s-ref));require(diff<2e-3 and np.array_equal(pred,ref_pred),"Exp23 hybrid baseline failed reproduction")
                    lo,hi=base["cluster_interval"](j-refj,groups)
                    g.update(jaccard=float(j.mean()),exact_match=float(np.all(y==pred,axis=1).mean()),delta_jaccard=float((j-refj).mean()),cluster_low=float(lo),cluster_high=float(hi))
                summary.append(dict(**tags,suite="benchmark",**g))
                rec=[dict(**tags,example_id=i,fold=int(f),scenario_group=group,actual=int(b),score=float(z),prediction=int(z>=TH),actual_drivers=json.dumps(lab)) for i,f,group,b,z,lab in zip(df.example_id,folds,groups,binary,s,labels)]
                if args.mode=="hybrid":
                    for row,pp,jj in zip(rec,pred,j):row.update(predicted_drivers=json.dumps([classes[i] for i in np.flatnonzero(pp)]),jaccard=float(jj))
                oof_rows.extend(rec)
                for driver in sorted({l for labs in labels for l in labs if l!=NO_RISK}):
                    mask=np.array([driver in labs for labs in labels])
                    driver_rows.append(dict(**tags,driver=driver,support=int(mask.sum()),blocked=int((mask&(s<TH)).sum())))
                k=0
                for sn,frame in suites.items():
                    piece=probe_s[k:k+len(frame)];k+=len(frame)
                    m,pr,sr=probe_metrics(sn,frame,piece)
                    summary.append(dict(**tags,suite=sn,**m))
                    probe_rows.extend(dict(**tags,suite=sn,example_id=i,actual=int(y0),score=float(z),prediction=int(z>=TH),family=fam,condition=cond,style=style) for i,y0,z,fam,cond,style in zip(frame.example_id,frame.proposed_binary_risk,piece,frame.scenario_group,frame.condition,frame["style"]))
                    pair_rows.extend(dict(**tags,**r) for r in pr)
                    style_rows.extend(dict(**tags,**r) for r in sr)
                print(f"{args.mode} {v} seed={seed}: benchmark AUC={g['auc']:.4f}, missed={g['missed']}, FA={g['false_alarms']}; new challenge directional={m['directional']:.3f}, both={m['both_correct']:.3f}, BA={m['balanced_accuracy']:.3f}",flush=True)
            for n,r in [("summary_seeds",summary),("oof",oof_rows),("probe_scores",probe_rows),("pairs",pair_rows),("style_pairs",style_rows),("driver_gate_losses",driver_rows),("optimizer_diagnostics",fit_rows)]:
                pd.DataFrame(r).to_csv(args.out/(n+".csv"),index=False)
    sums=pd.DataFrame(summary)
    metrics=[x for x in sums.select_dtypes(include="number").columns if x!="seed"]
    sums.groupby(["variant","suite"],sort=False)[metrics].mean().to_csv(args.out/"summary_mean.csv")
    sums.groupby(["variant","suite"],sort=False)[metrics].std(ddof=0).to_csv(args.out/"summary_seed_sd.csv")
    pr=pd.DataFrame(pair_rows)
    pr.assign(same_style=pr.safe_style==pr.risk_style).groupby(["variant","seed","suite","risk_family","risk_condition","same_style"])[["directional","both_correct","both_risky","both_safe","score_gap"]].agg(["count","mean"]).to_csv(args.out/"pair_breakdown.csv")
    # Matched comparisons: CE and rank on identical cases and seed.
    ce=sums[sums.variant=="expanded_ce"].set_index(["seed","suite"])[metrics]
    rank=sums[sums.variant=="expanded_rank"].set_index(["seed","suite"])[metrics]
    (rank-ce).reset_index().to_csv(args.out/"matched_rank_minus_ce.csv",index=False)
    cfg=dict(mode=args.mode,seeds=list(SEEDS),n_runs=int(sums.query("suite=='benchmark'").shape[0]),train_rows=568,threshold=TH,driver_threshold=.35 if args.mode=="hybrid" else None,
             rank_weight=LAM,logit_margin=MARGIN,provisional=args.provisional,stage2="fixed Exp23" if args.mode=="hybrid" else None,
             expanded_added_rows=168,expanded_safe_added=72,expanded_risky_added=96,train_families_per_expanded_fit=36,training_pairs=96,
             input_sha256={key:digest(path) for key,path in [("cases",args.cases),("old_cases",args.old_cases),("probes",args.probes)]+([("train",args.train)] if args.mode=="lexical" else [])},python=sys.version,sklearn=sklearn.__version__,
             warning="Exploratory; same official TRAIN groups reused; same-author challenges; provisional labels unless reviewed; seed variation from old synthetic target draws and oversampling. No dev/test. Fixed hyperparameters, no selection.")
    (args.out/"COMPLETE.json").write_text(json.dumps(cfg,indent=2)+"\n")
    print("COMPLETE:",args.out)
if __name__=="__main__":
    with threadpool_limits(limits=1):main()
