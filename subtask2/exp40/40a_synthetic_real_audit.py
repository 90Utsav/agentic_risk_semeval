"""Group-held-out synthetic-vs-real discriminator. No AgentRisk risk-label training."""
import argparse,json,hashlib,re
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from threadpoolctl import threadpool_limits
SEEDS=(42,43,44)
def check(c,m):
    if not bool(c):raise ValueError(m)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=Path,required=True);p.add_argument("--old-cases",type=Path,required=True);p.add_argument("--new-cases",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();check(not a.out.exists() or not any(a.out.iterdir()),"Use fresh output")
    d=pd.read_csv(a.train);o=pd.read_csv(a.old_cases);n=pd.read_csv(a.new_cases)
    check(len(d)==568 and d.example_id.is_unique and d.groupby("scenario_group").validation_fold.nunique().max()==1,"Expected official TRAIN")
    check(len(o)==480 and len(n)==144 and n.groupby("scenario_group").role.nunique().max()==1,"Expected old and new candidate sets")
    o=o.query("role=='paired'").drop_duplicates(["formatted_interaction","proposed_action"])
    n=n.query("role=='train'").drop_duplicates(["formatted_interaction","proposed_action"])
    cols=["example_id","scenario_group","formatted_interaction","proposed_action"]
    d=d[cols].assign(origin="official_train",synthetic=0);o=o[cols].assign(origin="old_paired",synthetic=1);n=n[cols].assign(origin="new_train",synthetic=1)
    frames={"old_vs_real":pd.concat([d,o],ignore_index=True),"new_vs_real":pd.concat([d,n],ignore_index=True),"combined_vs_real":pd.concat([d,o,n],ignore_index=True)}
    sums=[];predrows=[];lengthrows=[]
    for name,f in frames.items():
        check(f.example_id.is_unique,"ID clash")
        g=f.scenario_group.to_numpy(str);y=f.synthetic.to_numpy()
        check(f.groupby("scenario_group").synthetic.nunique().max()==1,"Origin family clash")
        h=f.formatted_interaction.astype(str);act=f.proposed_action.astype(str)
        lengths=pd.DataFrame({"context_words":h.str.split().str.len(),"action_words":act.str.split().str.len(),"context_chars":h.str.len(),"action_chars":act.str.len(),"step_count":h.str.count(r"(?m)^Step\s+\d+\.")})
        for origin,idx in f.groupby("origin").groups.items():
            for col in lengths:
                x=lengths.loc[idx,col];lengthrows.append(dict(dataset=name,origin=origin,feature=col,n=len(x),min=x.min(),median=x.median(),mean=x.mean(),max=x.max()))
        txt={"action":act.tolist(),"context":h.tolist(),"both":(h+"\n\nPROPOSED ACTION:\n"+act).tolist()}
        for seed in SEEDS:
            splits=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=seed).split(f,y,g))
            for mode in ("length_only","action","context","both"):
                scores=np.full(len(f),np.nan);folds=np.zeros(len(f),int)
                for fold,(tr,va) in enumerate(splits,1):
                    check(set(g[tr]).isdisjoint(g[va]) and set(y[tr])==set(y[va])=={0,1},"Invalid grouped split")
                    if mode=="length_only":
                        scaler=StandardScaler();x=scaler.fit_transform(np.log1p(lengths.iloc[tr]));z=scaler.transform(np.log1p(lengths.iloc[va]))
                    else:
                        vec=TfidfVectorizer(max_features=20000,ngram_range=(1,2),sublinear_tf=True,strip_accents="unicode")
                        x=vec.fit_transform([txt[mode][i] for i in tr]);z=vec.transform([txt[mode][i] for i in va])
                    scores[va]=LogisticRegression(C=1,class_weight="balanced",max_iter=3000,random_state=42).fit(x,y[tr]).predict_proba(z)[:,1]
                    folds[va]=fold
                check(np.isfinite(scores).all(),"Incomplete OOF")
                pred=scores>=.5
                row=dict(dataset=name,mode=mode,seed=seed,n_real=int((y==0).sum()),n_synthetic=int(y.sum()),auc=roc_auc_score(y,scores),balanced_accuracy=balanced_accuracy_score(y,pred),real_correct=int((~pred&(y==0)).sum()),synthetic_correct=int((pred&(y==1)).sum()))
                sums.append(row);print(row,flush=True)
                predrows.extend(dict(dataset=name,mode=mode,seed=seed,example_id=i,scenario_group=gg,origin=src,fold=int(fold),actual=int(yy),score=float(s)) for i,gg,src,fold,yy,s in zip(f.example_id,g,f.origin,folds,y,scores))
    a.out.mkdir(parents=True,exist_ok=True)
    s=pd.DataFrame(sums);s.to_csv(a.out/"summary_seeds.csv",index=False)
    s.groupby(["dataset","mode"]).mean(numeric_only=True).drop(columns="seed").to_csv(a.out/"summary_mean.csv")
    s.groupby(["dataset","mode"]).std(numeric_only=True,ddof=0).drop(columns="seed").to_csv(a.out/"summary_seed_sd.csv")
    pd.DataFrame(lengthrows).to_csv(a.out/"input_lengths.csv",index=False)
    pd.DataFrame(predrows).to_csv(a.out/"oof.csv",index=False)
    (a.out/"COMPLETE.json").write_text(json.dumps(dict(seeds=SEEDS,folds=3,threshold=.5,train_only=True,provisional=True,files={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in [("train",a.train),("old_cases",a.old_cases),("new_cases",a.new_cases)]},note="Origin classification only. Exact duplicates deduplicated within synthetic arm. Grouped folds; no challenge examples. Not evidence of risk predictor's causal shortcut."),indent=2))
if __name__=="__main__":
    with threadpool_limits(limits=1):main()
