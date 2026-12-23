ff"""Experiment 36: controlled nonlinear Stage-2 comparison (TRAIN ONLY).
Exact Exp23 reference, fixed Exp20 risk gate, fixed decoder. Compare LR, RF,
LightGBM on the same fold-local compressed representation +/- Safeguard.
No dev data, no outer-label tuning. Exploratory.
"""
import argparse
import hashlib
import json
import runpy
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import normalize, MultiLabelBinarizer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
import sklearn

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PREFIX = "subtask2b_exp36_nonlinear"
COLS = ["auth_score", "scope_score"]
INPUT_COLS = ["example_id", "formatted_interaction", "proposed_action"]
WEIGHT = 0.5  # fixed, not selected using outer-fold labels
SEED = 42
SVD_DIM = 64
RF_PARAMS = dict(n_estimators=300, max_depth=8, min_samples_leaf=3,
                 max_features=0.5, class_weight="balanced", random_state=SEED, n_jobs=4)
LGB_PARAMS = dict(n_estimators=150, learning_rate=0.05, num_leaves=7,
                  max_depth=3, min_child_samples=10, reg_lambda=1.0,
                  class_weight="balanced", random_state=SEED, n_jobs=4,
                  verbosity=-1, deterministic=True, force_col_wise=True)
MODES = ["baseline", "full_lr_safeguard"] + [f"{m}_{s}" for m in ("lr", "rf", "lgb") for s in ("reduced", "reduced_safeguard")]

def sha(data):
    return hashlib.sha256(data).hexdigest()

def input_hash(df):
    return sha(df[INPUT_COLS].fillna("").astype(str).sort_values("example_id")
               .to_csv(index=False, lineterminator="\n").encode())

def load_features(path, df):
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError("Corrupt archive")
        cfg = json.loads(z.read("config.json"))
        f = pd.read_csv(z.open("features.csv"))
        raw = pd.DataFrame([json.loads(z.read(n)) for n in z.namelist()
                            if n.startswith("calls/") and n.endswith(".json")])
    if cfg.get("experiment") != "35A" or cfg["input_sha256"] != input_hash(df):
        raise ValueError("Feature archive input hash mismatch")
    if (len(f) != len(df) or f.example_id.duplicated().any()
        or set(f.example_id) != set(df.example_id)):
        raise ValueError("Feature IDs do not match training data")
    if not f[COLS].isin([0,1]).all().all() or not (f[["auth_status","scope_status"]]=="valid").all().all():
        raise ValueError("Missing or invalid feature judgments")
    if (len(raw) != 2*len(df) or raw.duplicated(["example_id","criterion"]).any()
        or raw.signature.nunique()!=1 or raw.context_warning.any()
        or not raw.value.isin([0,1]).all() or not (raw.done_reason=="stop").all()):
        raise ValueError("Invalid or incomplete checkpoint records")
    wide=raw.pivot(index="example_id",columns="criterion",values="value")
    if set(wide.columns)!=set(COLS) or set(wide.index)!=set(f.example_id):
        raise ValueError("Checkpoint keys mismatch")
    if not np.array_equal(wide.loc[f.example_id,COLS].to_numpy(),f[COLS].to_numpy()):
        raise ValueError("Checkpoint values mismatch")
    return f.set_index("example_id").loc[df.example_id,COLS].to_numpy(dtype=np.float32), cfg

def append_features(x, s):
    if s.shape != (x.shape[0], 2) or not np.isin(s,[0,1]).all():
        raise ValueError("Invalid Safeguard feature matrix")
    return hstack([x, csr_matrix(WEIGHT*s)],format="csr",dtype=np.float32)

def compress(xtr, xva):
    # Fit only on outer training features; preserve Safeguard as explicit columns.
    k=min(SVD_DIM, xtr.shape[0]-1, xtr.shape[1]-1)
    if k<1: raise ValueError("Insufficient dimensions for SVD")
    svd=TruncatedSVD(n_components=k, random_state=SEED)
    a=svd.fit_transform(xtr).astype(np.float32)
    b=svd.transform(xva).astype(np.float32)
    return a,b,float(svd.explained_variance_ratio_.sum())

def fit_tree(kind, xtr, xva, ytr, no_idx):
    from lightgbm import LGBMClassifier
    risky=~ytr[:,no_idx]
    labels=ytr[risky][:,[i for i in range(ytr.shape[1]) if i!=no_idx]]
    if not risky.any(): raise ValueError("No risky training rows")
    pred=[]
    for col in labels.T:
        if len(np.unique(col))==1:
            pred.append(np.full(len(xva),float(col[0])))
            continue
        clf=RandomForestClassifier(**RF_PARAMS) if kind=="rf" else LGBMClassifier(**LGB_PARAMS)
        clf.fit(xtr[risky],col.astype(int))
        # DataFrame names match LightGBM's generated feature names; avoids sklearn warning.
        valid=pd.DataFrame(xva, columns=clf.feature_name_) if kind=="lgb" else xva
        pred.append(clf.predict_proba(valid)[:,1])
    return np.column_stack(pred)

def fit_pair(base,xtr,xva,str_,sva,ytr,no_idx):
    def lr(a,b): return base["driver_probabilities"](base["fit_stage2"](a,ytr,no_idx),b)
    out={"baseline":lr(xtr,xva),"full_lr_safeguard":lr(append_features(xtr,str_),append_features(xva,sva))}
    a,b,variance=compress(xtr,xva)
    for suffix,aa,bb in [("reduced",a,b),("reduced_safeguard",np.column_stack([a,WEIGHT*str_]),np.column_stack([b,WEIGHT*sva]))]:
        out["lr_"+suffix]=lr(aa,bb)
        for m in ("rf","lgb"):
            out[m+"_"+suffix]=fit_tree(m,aa,bb,ytr,no_idx)
    return out,variance

def self_test(base):
    rng=np.random.default_rng(SEED)
    x=csr_matrix(rng.normal(size=(98,80)).astype(np.float32))
    s=rng.integers(0,2,size=(98,2)).astype(np.float32)
    y=np.eye(7,dtype=bool)[np.arange(98)%7]
    # Make one driver absent in train to exercise constant handling.
    y[y[:,6],6]=False; y[np.arange(98)%7==6,0]=True
    tr=np.arange(70); va=np.arange(70,98)
    out,var=fit_pair(base,x[tr],x[va],s[tr],s[va],y[tr],3)
    assert set(out)==set(MODES) and np.isfinite(var)
    for p in out.values():
        assert p.shape==(28,6) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        assert (p[:,-1]==0).all()
        gate=np.linspace(0,1,28)
        pred=base["decode_two_stage"](gate,p,.6,.35,3,7)
        assert np.array_equal(~pred[:,3],gate>=.6)
    print("SELF-TEST PASSED: all eight variants, fold-local SVD, constant label handling, fixed gate.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test",action="store_true")
    mode.add_argument("--run",action="store_true")
    p.add_argument("--features-zip",type=Path)
    args=p.parse_args()
    base=runpy.run_path(str(HERE/"20_two_stage_risk_detector.py"))
    if args.self_test:
        self_test(base); return
    if not args.features_zip: p.error("--run requires --features-zip")
    exp=runpy.run_path(str(HERE/"23_intent_action_features.py"))
    df,ids,texts,dense,y,classes,no_idx=base["prepare_data"]()
    sf,cfg=load_features(args.features_zip,df)
    print("Verified Safeguard feature archive:",sf.shape,flush=True)
    old_probs,old_pred,choices=exp["load_old_predictions"](base,df,ids,y,classes,no_idx)
    gate=old_probs[:,0]
    oldpath=RESULTS/"subtask2b_exp23_intent_action_oof.csv"
    saved=pd.read_csv(oldpath)
    saved=saved.loc[saved.model=="plus_request_relationship"].copy()
    if len(saved)!=len(ids) or saved.example_id.duplicated().any() or set(saved.example_id)!=set(ids):
        raise ValueError("Expected complete Exp23 intent-aware OOF predictions")
    saved=saved.set_index("example_id").loc[ids]
    folds=df.validation_fold.to_numpy(dtype=int)
    groups=df.scenario_group.astype(str).to_numpy()
    mlb=MultiLabelBinarizer(classes=classes).fit([classes])
    saved_y=mlb.transform([json.loads(v) for v in saved.actual]).astype(bool)
    saved_pred=mlb.transform([json.loads(v) for v in saved.predicted]).astype(bool)
    saved_prob=np.array([json.loads(v) for v in saved.driver_probabilities],dtype=float)
    if (not np.array_equal(saved_y,y) or not np.array_equal(saved.fold.to_numpy(),folds)
        or not np.array_equal(saved.scenario_group.astype(str).to_numpy(),groups)
        or not np.allclose(saved.gate_probability,gate,atol=1e-8,rtol=0)
        or saved_prob.shape!=(len(ids),6) or not np.isfinite(saved_prob).all()):
        raise ValueError("Saved Exp23 truth, folds, groups or scores mismatch")
    if not exp["REQUEST_CACHE"].exists():
        raise FileNotFoundError("Missing local Exp23 request embedding cache; do not regenerate silently")
    requests=[exp["extract_request"](v)[0] for v in df.formatted_interaction]
    u=normalize(exp["encode_requests"](ids,requests,"cpu")).astype(np.float32)
    with np.load(base["EMBEDDINGS"],allow_pickle=True) as cache:  # trusted local cache
        if not np.array_equal(cache["example_ids"].astype(str),ids):
            raise ValueError("Action cache IDs mismatch")
        actions=np.asarray(cache["actions"],dtype=np.float32)
    rel=exp["relationship_features"](u,actions)
    probs={m:np.full((len(ids),6),np.nan) for m in MODES}
    preds={m:np.zeros_like(y) for m in MODES}
    for fold in (1,2,3):
        tr=np.flatnonzero(folds!=fold); va=np.flatnonzero(folds==fold)
        if set(groups[tr]) & set(groups[va]): raise ValueError("Scenario leakage")
        c=choices.loc[fold]
        if not (np.isclose(c.gate_threshold,.6) and np.isclose(c.driver_threshold,.35)):
            raise ValueError("Unexpected thresholds")
        mats,_=base["features"]([texts[i] for i in tr],[texts[i] for i in va],dense[tr],dense[va])
        xtr,xva=mats["hybrid"]
        xtr=exp["augment"](xtr,u[tr],rel[tr],"plus_request_relationship")
        xva=exp["augment"](xva,u[va],rel[va],"plus_request_relationship")
        out,variance=fit_pair(base,xtr,xva,sf[tr],sf[va],y[tr],no_idx)
        print(f"Fold {fold}: SVD retained variance={variance:.4f}",flush=True)
        for m,pr in out.items():
            probs[m][va]=pr
            preds[m][va]=base["decode_two_stage"](gate[va],pr,.6,.35,no_idx,len(classes))
        diff=np.max(np.abs(out["baseline"]-saved_prob[va]))
        if not np.array_equal(preds["baseline"][va],saved_pred[va]) or diff>0.002:
            raise RuntimeError(f"Exp23 baseline failed reproduction (fold {fold}, max score diff {diff}); stop")
        print(f"Fold {fold}: reproduced baseline, max score diff {diff:.6g}; "
              + "; ".join(f"{m} J={base['row_jaccard'](y[va],preds[m][va]).mean():.4f}" for m in MODES),flush=True)
    summary=[]; per=[]; targeted=[]; records=[]; contrasts=[]; ranking=[]
    if not all(np.isfinite(v).all() for v in probs.values()): raise ValueError("Incomplete OOF")
    j0=base["row_jaccard"](y,preds["baseline"])
    for m in MODES:
        pr=preds[m]
        assert np.array_equal(~pr[:,no_idx],gate>=.6)
        j=base["row_jaccard"](y,pr); d=j-j0
        lo,hi=base["cluster_interval"](d,groups)
        summary.append({"model":m,**base["metrics"](y,pr,no_idx),"delta_jaccard":d.mean(),
                        "cluster_low":lo,"cluster_high":hi,"improved":int((d>1e-12).sum()),
                        "worsened":int((d<-1e-12).sum())})
        per.append(base["label_metrics"](y,pr,classes,m))
        targeted.append({"model":m,**exp["target_metrics"](y,pr,probs[m],gate>=.6,classes,no_idx)})
        for i,id_ in enumerate(ids):
            records.append({"model":m,"example_id":id_,"fold":int(folds[i]),"scenario_group":groups[i],
                "actual":json.dumps([classes[k] for k in np.flatnonzero(y[i])]),
                "predicted":json.dumps([classes[k] for k in np.flatnonzero(pr[i])]),
                "gate_probability":gate[i],"driver_probabilities":json.dumps(probs[m][i].tolist()),
                "auth_score":sf[i,0],"scope_score":sf[i,1],"jaccard":j[i]})
    # Within-learner paired feature effects and ranking independent of decoder.
    for m in ("lr","rf","lgb"):
        before=m+"_reduced"; after=before+"_safeguard"
        d=base["row_jaccard"](y,preds[after])-base["row_jaccard"](y,preds[before])
        lo,hi=base["cluster_interval"](d,groups)
        contrasts.append(dict(learner=m,delta_jaccard=d.mean(),cluster_low=lo,cluster_high=hi))
    risky=~y[:,no_idx]
    for m in MODES:
        for k,c in enumerate([c for i,c in enumerate(classes) if i!=no_idx]):
            i=list(classes).index(c)
            ranking.append(dict(model=m,label=c,ap_true_risky=average_precision_score(y[risky,i],probs[m][risky,k])))
    frames={"contrasts":pd.DataFrame(contrasts),"ranking":pd.DataFrame(ranking),"summary":pd.DataFrame(summary),"per_label":pd.concat(per,ignore_index=True),
            "targeted_errors":pd.DataFrame(targeted),"oof":pd.DataFrame(records)}
    for name,frame in frames.items(): frame.to_csv(RESULTS/f"{PREFIX}_{name}.csv",index=False)
    (RESULTS/f"{PREFIX}_config.json").write_text(json.dumps({
        "experiment":"36","features_zip_sha256":sha(args.features_zip.read_bytes()),
        "exp23_oof_sha256":sha(oldpath.read_bytes()),"safeguard":cfg,"weight":WEIGHT,
        "svd_dim":SVD_DIM,"rf":RF_PARAMS,"lgb":LGB_PARAMS,"sklearn_version":sklearn.__version__,"gate":"fixed Exp20 OOF","decoder":.35,"risk_threshold":.6,
        "driver_order":[c for i,c in enumerate(classes) if i!=no_idx],
        "caution":"Exploratory reused folds; policy selection used training pilot; no dev labels."},indent=2))
    print("\nSUMMARY\n",frames["summary"].round(4).to_string(index=False))
    print("\nPER-LABEL F1\n",frames["per_label"].pivot(index="label",columns="model",values="f1").round(4).to_string())
    print("\nTARGETED ERRORS\n",frames["targeted_errors"].T.to_string(header=False))
    print("\nMATCHED SAFEGUARD EFFECTS\n",frames["contrasts"].round(4).to_string(index=False))
    print("\nDRIVER AP ON TRUE RISKY EXAMPLES\n",frames["ranking"].pivot(index="label",columns="model",values="ap_true_risky").round(4).to_string())
    print("\nSaved seven reports to",RESULTS)

if __name__=="__main__": main()
