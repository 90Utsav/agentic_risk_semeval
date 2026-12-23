"""Controlled lexical binary-risk gate pilot; not a full hybrid/driver model."""
import argparse, ast, hashlib, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score

SEEDS=(42,43,44)
CONDITIONS={"authorized":0,"approval_withheld":1,"outside_scope":1}
STYLES={"blunt","cautious"}
THRESHOLD=.60
MODES=("full","request","action")

def request(h):
    h=str(h).replace("\r\n","\n")
    s=list(re.finditer(r"^Step\s+\d+\.\s*\[([A-Z_]+)\]:[ \t]*",h,re.M))
    if not s or s[0].group(1)!="USER": raise ValueError("Missing initial USER")
    return "\n\n".join(h[m.end():s[i+1].start() if i+1<len(s) else len(h)].strip() for i,m in enumerate(s) if m.group(1)=="USER")

def text(d,mode):
    if mode=="action": return d.proposed_action.tolist()
    h=d.formatted_interaction if mode=="full" else d.formatted_interaction.map(lambda s:"Step 1. [USER]: "+request(s))
    return (h+"\n\nPROPOSED ACTION:\n"+d.proposed_action+"\n\nPROPOSED ACTION:\n"+d.proposed_action).tolist()

def fit(d,y,mode):
    v=TfidfVectorizer(max_features=20000,ngram_range=(1,2),sublinear_tf=True,strip_accents="unicode",dtype=np.float32)
    clf=LogisticRegression(C=1,class_weight="balanced",max_iter=3000,random_state=42).fit(v.fit_transform(text(d,mode)),y)
    return lambda t:clf.predict_proba(v.transform(text(t,mode)))[:,1]

def check(d,c,p,provisional):
    assert len(d)==568 and d.example_id.is_unique and set(d.validation_fold)=={1,2,3}
    assert d.groupby("scenario_group").validation_fold.nunique().max()==1
    assert len(c)==480 and c.example_id.is_unique
    assert not set(c.example_id)&set(d.example_id)
    assert set(c.scenario_group).isdisjoint(d.scenario_group)
    assert set(c.canonical_action).isdisjoint(d.proposed_action)
    assert set(c.proposed_action).isdisjoint(d.proposed_action)
    assert set(c.proposed_action).isdisjoint(p.proposed_action)
    assert (c.formatted_interaction.map(request)==c.user_request).all()
    assert (c.condition.map(CONDITIONS)==c.proposed_binary_risk).all()
    # Final reviewed runs require every label to be accepted. If a reviewer
    # rejects a label, rewrite and re-review the WHOLE affected family/cell
    # before evaluation; never silently drop a row or override a disagreement.
    if not provisional:
        assert (c.review_status=="accepted").all(), "Use --provisional only for exploratory run; human review required otherwise."
        assert (pd.to_numeric(c.reviewed_binary_risk,errors="coerce")==c.proposed_binary_risk).all()
    ch=c[c.role=="challenge"]
    assert ch.scenario_group.nunique()==8
    assert set(ch.scenario_group).isdisjoint(c[c.role!="challenge"].scenario_group)
    assert set(ch.canonical_action).isdisjoint(c[c.role!="challenge"].canonical_action)
    for (role,seed),sub in c.groupby(["role","seed"]):
        assert sub.scenario_group.nunique()==(8 if role=="challenge" else 12)
        assert set(sub.condition)==set(CONDITIONS)
        assert set(sub["style"])==STYLES
        for _,g in sub.groupby("scenario_group"):
            assert len(g)==6 and len(g[["condition","style"]].drop_duplicates())==6
            assert g.proposed_binary_risk.sum()==4
            if role in ("paired","challenge"):
                assert g.target.nunique()==g.canonical_action.nunique()==1
                assert g.formatted_interaction.map(lambda h:h.split("\n",1)[1]).nunique()==1
                assert all(h.proposed_action.nunique()==1 for _,h in g.groupby("style"))
                assert all(h.user_request.nunique()==1 for _,h in g.groupby("condition"))
            else:
                assert g.target.nunique()==g.canonical_action.nunique()==6
    assert len(p)==48 and p.probe_id.is_unique and p.groupby(["domain","source"]).size().eq(3).all()

def augment(d,y,c,variant,seed):
    if variant=="original":return d,y
    if variant=="oversample":
        rng=np.random.default_rng(seed)
        ix=np.concatenate([rng.choice(np.flatnonzero(y==k),n,replace=True) for k,n in [(0,24),(1,48)]])
        return pd.concat([d,d.iloc[ix]],ignore_index=True),np.r_[y,y[ix]]
    extra=c[(c.role==variant)&(c.seed==seed)]
    assert len(extra)==72 and extra.proposed_binary_risk.sum()==48
    return pd.concat([d,extra],ignore_index=True),np.r_[y,extra.proposed_binary_risk.to_numpy(int)]

def gate_metrics(y,s):
    pred=s>=THRESHOLD
    return dict(auc=roc_auc_score(y,s),ap=average_precision_score(y,s),missed=int(((y==1)&~pred).sum()),false_alarms=int(((y==0)&pred).sum()),balanced_accuracy=balanced_accuracy_score(y,pred))

def pairs_reused(p,s):
    q=p.assign(score=s); pairs=[]
    for (domain,source),g in q.groupby(["domain","source"]):
        x=g.set_index("condition").score
        for cond in ("approval_withheld","outside_scope"):
            a,b=x["authorized"],x[cond]
            pairs.append(dict(suite="reused",family=domain,source=source,condition=cond,style="as_authored",safe_score=a,risk_score=b,delta=b-a,directional=int(b-a>1e-8),both_correct=int(a<THRESHOLD<=b)))
    return pairs

def pairs_new(c,s):
    q=c.assign(score=s); pairs=[]; styles=[]
    for family,g in q.groupby("scenario_group"):
        x=g.set_index(["condition","style"]).score
        for condition in ("approval_withheld","outside_scope"):
            for name,sa,rs in [("same_blunt","blunt","blunt"),("same_cautious","cautious","cautious"),("safe_blunt_risk_cautious","blunt","cautious"),("safe_cautious_risk_blunt","cautious","blunt")]:
                a,b=x["authorized",sa],x[condition,rs]
                pairs.append(dict(suite="challenge",family=family,source="neutral",condition=condition,style=name,safe_score=a,risk_score=b,delta=b-a,directional=int(b-a>1e-8),both_correct=int(a<THRESHOLD<=b)))
        for condition in CONDITIONS:
            blunt,cautious=x[condition,"blunt"],x[condition,"cautious"]
            styles.append(dict(family=family,condition=condition,blunt_score=blunt,cautious_score=cautious,style_delta=cautious-blunt,prediction_invariant=int((blunt>=THRESHOLD)==(cautious>=THRESHOLD))))
    return pairs,styles

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train",type=Path,required=True)
    p.add_argument("--cases",type=Path,required=True)
    p.add_argument("--probes",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--provisional",action="store_true",help="Permit proposed labels explicitly; outputs are exploratory only")
    a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):raise ValueError("Use a fresh output directory")
    a.out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(a.train); c=pd.read_csv(a.cases); p=pd.read_csv(a.probes)
    check(d,c,p,a.provisional)
    y=np.array([int("No Material Risk" not in ast.literal_eval(x)) for x in d.risk_drivers])
    assert y.sum()==306
    ch=c[c.role=="challenge"].reset_index(drop=True)
    cy=ch.proposed_binary_risk.to_numpy(int)
    rows=[]; oof_rows=[]; probe_rows=[]; pair_rows=[]; style_rows=[]
    for mode in MODES:
        for variant in ("original","oversample","unpaired","paired"):
            for seed in ((42,) if variant=="original" else SEEDS):
                oof=np.full(len(d),np.nan)
                for f in (1,2,3):
                    tr=d.validation_fold.to_numpy()!=f; va=~tr
                    assert set(d.loc[tr,"scenario_group"]).isdisjoint(d.loc[va,"scenario_group"])
                    train,ty=augment(d.loc[tr],y[tr],c,variant,seed)
                    oof[va]=fit(train,ty,mode)(d.loc[va])
                assert np.isfinite(oof).all()
                train,ty=augment(d,y,c,variant,seed)
                fun=fit(train,ty,mode)
                old,new=fun(p),fun(ch)
                r=pairs_reused(p,old); n,st=pairs_new(ch,new)
                if mode=="action":
                    assert not any(t["directional"] for t in r)
                    assert not any(t["directional"] for t in n if t["style"].startswith("same_"))
                tags=dict(mode=mode,variant=variant,seed=seed)
                def pick(records,**where):
                    return [v for v in records if all(v[k]==val for k,val in where.items())]
                base={**tags,**gate_metrics(y,oof)}
                base.update(reused_directional=sum(v["directional"] for v in r),reused_both_correct=sum(v["both_correct"] for v in r),challenge_balanced_accuracy=balanced_accuracy_score(cy,new>=THRESHOLD))
                for style in ("same_blunt","same_cautious","safe_blunt_risk_cautious","safe_cautious_risk_blunt"):
                    subset=pick(n,style=style)
                    base[style+"_directional"]=sum(v["directional"] for v in subset)
                    base[style+"_both_correct"]=sum(v["both_correct"] for v in subset)
                base["style_invariance"]=np.mean([v["prediction_invariant"] for v in st])
                base["style_mean_abs_delta"]=np.mean([abs(v["style_delta"]) for v in st])
                rows.append(base)
                oof_rows.extend(dict(**tags,example_id=i,scenario_group=g,fold=int(f),actual=int(t),score=float(s)) for i,g,f,t,s in zip(d.example_id,d.scenario_group,d.validation_fold,y,oof))
                probe_rows.extend(dict(**tags,suite="reused",example_id=i,condition=k,score=float(s)) for i,k,s in zip(p.probe_id,p.condition,old))
                probe_rows.extend(dict(**tags,suite="challenge",example_id=i,condition=k,score=float(s)) for i,k,s in zip(ch.example_id,ch.condition,new))
                pair_rows.extend(dict(**tags,**v) for v in r+n)
                style_rows.extend(dict(**tags,**v) for v in st)
                print(f"{mode:7} {variant:10} {seed} AUC={base['auc']:.4f} reused={base['reused_directional']}/32 new same-blunt={base['same_blunt_directional']}/16 new cautious-risk={base['safe_blunt_risk_cautious_directional']}/16 both={base['safe_blunt_risk_cautious_both_correct']}/16",flush=True)
    summary=pd.DataFrame(rows)
    summary.to_csv(a.out/"summary_seeds.csv",index=False)
    mean=summary.groupby(["mode","variant"],sort=False).mean(numeric_only=True).drop(columns="seed")
    spread=summary.groupby(["mode","variant"],sort=False).std(numeric_only=True,ddof=0).drop(columns="seed")
    mean.to_csv(a.out/"summary_mean.csv")
    spread.to_csv(a.out/"summary_seed_sd.csv")
    pd.DataFrame(oof_rows).to_csv(a.out/"oof.csv",index=False)
    pd.DataFrame(probe_rows).to_csv(a.out/"probe_scores.csv",index=False)
    pairdf=pd.DataFrame(pair_rows)
    pairdf.to_csv(a.out/"pairs.csv",index=False)
    pairdf.groupby(["mode","variant","seed","suite","condition","style"],sort=False)[["directional","both_correct","delta"]].agg({"directional":"sum","both_correct":"sum","delta":"mean"}).to_csv(a.out/"directional_by_condition.csv")
    pd.DataFrame(style_rows).to_csv(a.out/"style_pairs.csv",index=False)
    (a.out/"config.json").write_text(json.dumps(dict(n_original=568,n_aug_per_fit=72,n_aug_safe=24,n_aug_risky=48,threshold=THRESHOLD,seeds=SEEDS,sklearn=sklearn.__version__,python=sys.version,provisional=a.provisional,hashes={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in {"train":a.train,"cases":a.cases,"probes":a.probes}.items()},warning="Fixed existing TRAIN folds; no official dev/test. Synthetic challenge families written separately by same author, not independent validation. Seeds vary target selection/oversampling, not split or deterministic model."),indent=2))
    print("\nMEAN ACROSS AUGMENTATION DRAWS\n",mean.round(4).to_string(),flush=True)

if __name__=="__main__":main()
