"""Family cluster bootstrap for completed exploratory audits (not independent test)."""
from pathlib import Path
import argparse,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
def main():
 p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parent.parent);a=p.parse_args()
 r=a.root; rng=np.random.default_rng(20261219);B=1000
 x=pd.read_csv(r/"exp40/synthetic_real_results/oof.csv");rows=[]
 for (d,mode,seed),f in x.groupby(["dataset","mode","seed"]):
  y=f.actual.to_numpy();s=f.score.to_numpy()
  groups=[[v.to_numpy() for _,v in f.reset_index(drop=True).query("actual==@lab").groupby("scenario_group").groups.items()] for lab in (0,1)]
  boot=[]
  for _ in range(B):
   idx=np.concatenate([g[i] for g in groups for i in rng.integers(len(g),size=len(g))])
   boot.append([roc_auc_score(y[idx],s[idx]),balanced_accuracy_score(y[idx],s[idx]>=.5)])
  for k,m in enumerate(["auc","balanced_accuracy"]):
   lo,hi=np.percentile(np.array(boot)[:,k],[2.5,97.5])
   rows.append(dict(dataset=d,mode=mode,seed=seed,metric=m,low=lo,high=hi,n_boot=B))
 pd.DataFrame(rows).to_csv(r/"exp40/synthetic_real_results/cluster_intervals.csv",index=False)
 x=pd.read_csv(r/"exp39/results_lexical/pairs.csv").query("suite=='challenge39'")
 rows=[];original=x.query("variant=='original'").set_index(["family","risk_condition","safe_style","risk_style"])
 for (variant,seed),f in x.groupby(["variant","seed"]):
  f=f.set_index(original.index.names)
  for metric in ["directional","both_correct"]:
   t=pd.DataFrame({"value":f[metric],"delta":f[metric]-original[metric]}).groupby("family").mean()
   for measure in ["value","delta"]:
    v=t[measure].to_numpy();b=v[rng.integers(len(v),size=(B,len(v)))].mean(1)
    lo,hi=np.percentile(b,[2.5,97.5])
    rows.append(dict(variant=variant,seed=seed,metric=metric,measure=measure,estimate=v.mean(),low=lo,high=hi,n_families=len(v),n_boot=B))
 pd.DataFrame(rows).to_csv(r/"exp39/results_lexical/challenge39_cluster_intervals.csv",index=False)
if __name__=="__main__":main()
