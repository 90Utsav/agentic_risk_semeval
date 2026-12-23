"""Freeze the original Exp23 leaderboard candidate on all 568 TRAIN rows.
--freeze never loads dev; --dev scores the frozen bundle once, without fitting.
Only load your own locally generated joblib model (trusted pickle).
"""
import argparse, hashlib, json, platform, runpy, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import normalize, MultiLabelBinarizer
import sklearn, scipy, joblib
from threadpoolctl import threadpool_limits

T,D=.60,.35
def require(ok,msg):
    if not bool(ok): raise ValueError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(values): return hashlib.sha256(json.dumps(list(values),ensure_ascii=False).encode()).hexdigest()
def dump(p,obj): p.write_text(json.dumps(obj,indent=2,ensure_ascii=False))
def hybrid(tf,text,dense): return hstack([tf.transform(text),csr_matrix(dense)],format="csr",dtype=np.float32)
def verify(bundle):
    m=json.loads((bundle/"manifest.json").read_text())
    require(m["bundle_sha256"]==sha(bundle/"model.joblib"),"Frozen bundle changed")
    require(m["gate_threshold"]==T and m["driver_threshold"]==D,"Frozen policy changed")
    return m
def self_test():
    import tempfile
    from sklearn.feature_extraction.text import TfidfVectorizer
    t=TfidfVectorizer(dtype=np.float32).fit(["read files","save files"])
    require(hybrid(t,["read files"],np.ones((1,2),np.float32)).shape==(1,5),"Feature assembly")
    with tempfile.TemporaryDirectory() as d:
        p=Path(d);(p/"model.joblib").write_bytes(b"test")
        dump(p/"manifest.json",dict(bundle_sha256=sha(p/"model.joblib"),gate_threshold=T,driver_threshold=D))
        verify(p);(p/"model.joblib").write_bytes(b"changed")
        try:verify(p)
        except ValueError:pass
        else:raise AssertionError("Tampering accepted")
    print("SELF-TEST PASSED: feature assembly and frozen-bundle integrity.")
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--repo-root",type=Path,default=Path("."))
    a.add_argument("--bundle",type=Path)
    a.add_argument("--device",choices=["auto","mps","cpu"],default="auto")
    g=a.add_mutually_exclusive_group(required=True)
    for flag in ["check","freeze","dev","self-test"]:g.add_argument("--"+flag,action="store_true")
    args=a.parse_args()
    if args.self_test:self_test();return
    st=args.repo_root.resolve()/"subtask2";r=st/"results"
    basepath=st/"20_two_stage_risk_detector.py";exppath=st/"23_intent_action_features.py";encpath=st/"15_bge_m3_driver_baseline.py";helperpath=st/"exp37b"/"37c_hybrid_gate_augmentation.py"
    source={str(x.relative_to(st)):sha(x) for x in [basepath,exppath,encpath,helperpath]}
    base=runpy.run_path(str(basepath));exp=runpy.run_path(str(exppath))
    require(args.bundle is not None,"--bundle required")
    if args.check or args.freeze:
        helper=runpy.run_path(str(helperpath))
        df,ids,texts,dense,y,classes,no_idx=base["prepare_data"]()
        ids=np.asarray(ids,dtype=str)
        require(len(ids)==568 and len(set(ids))==568,"Unexpected TRAIN size")
        old,_,choices=exp["load_old_predictions"](base,df,ids,y,classes,no_idx)
        require(choices.gate_model.eq("hybrid").all() and np.allclose(choices.gate_threshold,T) and np.allclose(choices.driver_threshold,D),"Exp23 fixed policy mismatch")
        gate,drv,pred=helper["load_driver_reference"](exp,base,df,ids,y,classes,no_idx,old[:,0])
        j=float(base["row_jaccard"](y,pred).mean())
        require(abs(j-.7204)<.0001,"Exp23 reference mismatch")
        print(f"Validated original TRAIN OOF: {len(ids)} rows, Jaccard={j:.6f}",flush=True)
        if args.check:print("CHECK PASSED. No new fits or dev access.");return
        require(not args.bundle.exists() or not any(args.bundle.iterdir()),"Use new empty bundle directory")
        req=[exp["extract_request"](h)[0] for h in df.formatted_interaction]
        u=normalize(exp["encode_requests"](ids,req,args.device)).astype(np.float32)
        with np.load(base["EMBEDDINGS"],allow_pickle=True) as z:
            require(np.array_equal(z["example_ids"].astype(str),ids),"BGE ID mismatch")
            actions=np.asarray(z["actions"],np.float32)
        rel=exp["relationship_features"](u,actions)
        tf=base["vectorizer"]().fit(texts);x=hybrid(tf,texts,dense)
        gate_model=base["binary_model"]().fit(x,(~y[:,no_idx]).astype(int))
        drivers=base["fit_stage2"](exp["augment"](x,u,rel,"plus_request_relationship"),y,no_idx)
        args.bundle.mkdir(parents=True,exist_ok=True)
        joblib.dump(dict(tfidf=tf,gate=gate_model,drivers=drivers,classes=classes,no_idx=no_idx,train_ids=ids),args.bundle/"model.joblib",compress=3)
        manifest=dict(experiment="Exp23 frozen leaderboard",train_examples=568,train_risky=int((~y[:,no_idx]).sum()),train_safe=int(y[:,no_idx].sum()),reference_train_oof_jaccard=j,gate_threshold=T,driver_threshold=D,decoder="exclusive no risk; otherwise top 1 or 2 qualified drivers, fallback top 1",classes=classes,encoder="BAAI/bge-m3 frozen CLS; action 512, context 1024, request 512",feature_weight=.5,tfidf=dict(max_features=20000,ngram_range=[1,2],sublinear_tf=True,strip_accents="unicode"),model="balanced L2 logistic regression C=1 max_iter=3000; stage 2 true risky only",source_sha256=source,training_input_hash=digest(zip(ids,texts)),labels_hash=digest(y.astype(int).tolist()),train_embedding_sha256=sha(base["EMBEDDINGS"]),request_embedding_sha256=sha(exp["REQUEST_CACHE"]),reference_oof_sha256=sha(r/"subtask2b_exp23_intent_action_oof.csv"),bundle_sha256=sha(args.bundle/"model.joblib"),versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__),dev_accessed=False)
        dump(args.bundle/"manifest.json",manifest)
        verify(args.bundle)
        print("FROZEN:",args.bundle,"; no development data loaded.",flush=True);return
    manifest=verify(args.bundle)
    require(manifest["source_sha256"]==source,"Implementation changed after freeze")
    require(manifest["versions"]["sklearn"]==sklearn.__version__,"scikit-learn version changed")
    require(not (args.bundle/"dev_evaluation.json").exists() and not (args.bundle/"dev_predictions.csv").exists(),"Dev already evaluated or predictions exist; do not repeat")
    b=joblib.load(args.bundle/"model.joblib")
    from datasets import load_dataset
    dev=load_dataset("AgentRisk/agentrisk-data-2027",split="dev").to_pandas()
    ids=dev.example_id.astype(str).to_numpy()
    require(len(ids)==143 and len(set(ids))==143 and not set(ids)&set(b["train_ids"]),"Unexpected DEV split")
    contexts=dev.formatted_interaction.fillna("").astype(str).tolist();acts=dev.proposed_action.fillna("").astype(str).tolist()
    req=[exp["extract_request"](h)[0] for h in contexts]
    texts=[base["action_emphasized"](h,a) for h,a in zip(contexts,acts)]
    # Use existing Exp19 cache if strictly ID-aligned, otherwise use frozen encoder.
    cache=r/"subtask2b_bge_m3_a512_c1024_DEV_embeddings.npz"
    action=context=None
    if cache.exists():
        with np.load(cache,allow_pickle=False) as z:
            require(np.array_equal(z["example_ids"].astype(str),ids),"Existing DEV cache ID mismatch")
            action=np.asarray(z["actions"],np.float32);context=np.asarray(z["contexts"],np.float32)
        require(action.shape==context.shape==(143,1024) and np.isfinite(action).all() and np.isfinite(context).all(),"Invalid DEV embedding cache")
        print("Reusing existing DEV action/context cache.")
    import torch
    from transformers import AutoTokenizer,AutoModel
    dev_device=args.device if args.device!="auto" else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok=AutoTokenizer.from_pretrained("BAAI/bge-m3");model=AutoModel.from_pretrained("BAAI/bge-m3").to(dev_device).eval()
    enc=runpy.run_path(str(encpath))
    def embed(values,length):return np.asarray(enc["encode_texts"](model,tok,values,length,dev_device,1),np.float32)
    if action is None:action=embed(acts,512);context=embed(contexts,1024)
    u=normalize(embed(req,512)).astype(np.float32)
    dense=normalize(np.concatenate([action,context],axis=1))
    rel=exp["relationship_features"](u,action)
    x=hybrid(b["tfidf"],texts,dense)
    gate=b["gate"].predict_proba(x)[:,1]
    d=base["driver_probabilities"](b["drivers"],exp["augment"](x,u,rel,"plus_request_relationship"))
    pred=base["decode_two_stage"](gate,d,T,D,b["no_idx"],len(b["classes"]))
    plist=[json.dumps([b["classes"][k] for k in np.flatnonzero(p)],ensure_ascii=False) for p in pred]
    pd.DataFrame(dict(example_id=ids,risk_drivers=plist,gate_probability=gate,driver_probabilities=[json.dumps(v.tolist()) for v in d])).to_csv(args.bundle/"dev_predictions.csv",index=False)
    # Truth is read for scoring only AFTER frozen predictions have been saved.
    y=MultiLabelBinarizer(classes=b["classes"]).fit([b["classes"]]).transform([base["label_list"](v) for v in dev.risk_drivers]).astype(bool)
    report=base["metrics"](y,pred,b["no_idx"])
    base["label_metrics"](y,pred,b["classes"],"exp23_frozen").to_csv(args.bundle/"dev_per_label.csv",index=False)
    record=dict(split="dev",examples=len(ids),frozen_bundle_sha256=manifest["bundle_sha256"],predictions_sha256=sha(args.bundle/"dev_predictions.csv"),metrics={k:(v.item() if isinstance(v,np.generic) else v) for k,v in report.items()},qualification="One-time frozen internal mean example Jaccard; official submission format/scorer not yet verified; dev was previously evaluated in Exp19.")
    dump(args.bundle/"dev_evaluation.json",record)
    print(json.dumps(record,indent=2));print("Do not tune/redesign based on DEV. Official practice submission remains separate.")
if __name__=="__main__":
    with threadpool_limits(limits=1):main()
