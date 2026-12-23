"""Read a COMPLETE Exp39 run, check its saved metrics and trace paired gate errors.
Descriptive only: never selects a threshold, model, or ranking weight.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
def require(c,m):
    if not bool(c):raise ValueError(m)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    cfg=json.loads((a.input/"COMPLETE.json").read_text())
    require(cfg["n_runs"]==13 and cfg["threshold"]==.60,"Unexpected completed policy")
    t=cfg["threshold"]
    o=pd.read_csv(a.input/"oof.csv");q=pd.read_csv(a.input/"probe_scores.csv");pairs=pd.read_csv(a.input/"pairs.csv");ss=pd.read_csv(a.input/"summary_seeds.csv");opt=pd.read_csv(a.input/"optimizer_diagnostics.csv")
    require(len(o)==13*568 and len(q)==13*144 and len(pairs)==13*(32+64+48),"Unexpected run coverage")
    require(o.groupby(["variant","seed"]).size().eq(568).all() and not o.duplicated(["variant","seed","example_id"]).any(),"OOF duplication/loss")
    require(q.groupby(["variant","seed","suite"]).size().eq(48).all() and not q.duplicated(["variant","seed","suite","example_id"]).any(),"Probe duplication/loss")
    for df in [o,q]:
        require(df.score.between(0,1).all() and df.prediction.eq((df.score>=t).astype(int)).all(),"Decision mismatch")
        require(df.actual.isin([0,1]).all(),"Unexpected actual labels")
    reference=o.query("variant=='original'").set_index("example_id")[["actual","fold","scenario_group","actual_drivers"]].sort_index()
    for _,d in o.groupby(["variant","seed"]):
        pd.testing.assert_frame_equal(d.set_index("example_id")[reference.columns].sort_index(),reference)
    for r in ss.itertuples(index=False):
        df=o if r.suite=="benchmark" else q[q.suite==r.suite]
        d=df[(df.variant==r.variant)&(df.seed==r.seed)]
        risk=d.actual.eq(1);ok=d.prediction.eq(d.actual)
        expected=dict(auc=roc_auc_score(d.actual,d.score),ap=average_precision_score(d.actual,d.score),missed=int((risk&~ok).sum()),false_alarms=int((~risk&~ok).sum()),balanced_accuracy=ok.groupby(d.actual).mean().mean())
        for k,v in expected.items():require(np.isclose(getattr(r,k),v,atol=1e-8),f"Metric mismatch {r.variant}/{r.seed}/{r.suite}/{k}")
        if r.suite!="benchmark":
            pr=pairs[(pairs.variant==r.variant)&(pairs.seed==r.seed)&(pairs.suite==r.suite)]
            require(np.isclose(r.directional,pr.directional.mean()) and np.isclose(r.both_correct,pr.both_correct.mean()),"Pair summary mismatch")
    require(pairs.both_correct.eq(((pairs.safe_score<t)&(pairs.risk_score>=t)).astype(int)).all(),"Pair classification mismatch")
    require(pairs.directional.eq((pairs.risk_score-pairs.safe_score>1e-8).astype(int)).all(),"Pair direction mismatch")
    require(len(opt)==12 and opt.pair_count.eq(96).all() and opt.pair_families.eq(36).all(),"Missing optimization records")
    def summarize(x,keys):
        return x.groupby(keys).agg(n=("score","size"),mean_score=("score","mean"),min_score=("score","min"),max_score=("score","max"),mean_risk_call=("prediction","mean")).reset_index()
    ce=o[o.variant=="expanded_ce"];rank=o[o.variant=="expanded_rank"]
    m=ce.merge(rank,on=["seed","example_id"],suffixes=("_ce","_rank"),validate="one_to_one")
    require(len(m)==3*568 and m.actual_ce.eq(m.actual_rank).all(),"Matched official IDs mismatch")
    m["score_delta"]=m.score_rank-m.score_ce
    act=m.actual_ce==1;before=m.prediction_ce>0;after=m.prediction_rank>0
    m["transition"]=np.select([act&~before&after,act&before&~after,~act&~before&after,~act&before&~after],["recovered_risk","new_miss","new_false_alarm","false_alarm_removed"],default="unchanged")
    require(not a.out.exists() or not any(a.out.iterdir()),"Use fresh analysis output")
    a.out.mkdir(parents=True,exist_ok=True)
    summarize(o,["variant","seed","actual"]).to_csv(a.out/"benchmark_class_scores.csv",index=False)
    summarize(q,["variant","seed","suite","actual"]).to_csv(a.out/"probe_class_scores.csv",index=False)
    m[m.transition!="unchanged"].to_csv(a.out/"changed_cases_rank_vs_ce.csv",index=False)
    m.groupby(["seed","transition"]).size().rename("n").to_csv(a.out/"matched_transitions.csv")
    m.groupby(["seed","actual_ce"]).score_delta.agg(["mean","median","min","max"]).to_csv(a.out/"benchmark_score_shifts.csv")
    ch=pairs.query("suite=='challenge39'").copy()
    ch.groupby(["variant","seed","risk_family"])[["directional","both_correct","both_safe","both_risky","score_gap"]].mean().to_csv(a.out/"challenge39_by_driver.csv")
    # A score pair can be directionally correct but not straddle threshold.
    ch[(ch.directional==1)&(ch.both_correct==0)].to_csv(a.out/"ordered_but_wrong_challenge39.csv",index=False)
    (a.out/"validation.json").write_text(json.dumps(dict(status="PASS",runs=13,benchmark_rows=len(o),probe_rows=len(q),pair_rows=len(pairs),notes="No threshold selection; same-family probes and correlated seeds, provisional as stated in source config"),indent=2)+"\n")
    print("VALIDATED:",len(o),"benchmark OOF rows,",len(q),"probe scores,",len(pairs),"pair comparisons.",flush=True)
    print(m.groupby(["seed","transition"]).size().to_string())
if __name__=="__main__":main()
