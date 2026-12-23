"""Deduplicate exact text for manual review; propagate exact-text decisions only."""
import argparse,hashlib,json
from pathlib import Path
import pandas as pd

def keys(df):
    return df.apply(lambda r:hashlib.sha256(json.dumps([r.formatted_interaction,r.proposed_action],ensure_ascii=False).encode()).hexdigest(),axis=1)

def export(cases,out):
    c=pd.read_csv(cases,keep_default_na=False)
    c["review_id"]=keys(c)
    assert c.groupby("review_id").proposed_binary_risk.nunique().max()==1
    u=c.drop_duplicates("review_id").copy()
    count=c.review_id.value_counts()
    u["occurrences"]=u.review_id.map(count)
    u["review_status"]="pending";u["reviewed_binary_risk"]="";u["review_notes"]=""
    cols=["review_id","scenario_group","condition","style","target","user_request","formatted_interaction","proposed_action","proposed_binary_risk","review_rationale","material_consequence","occurrences","review_status","reviewed_binary_risk","review_notes"]
    u[cols].sort_values(["scenario_group","target","condition","style"]).to_csv(out,index=False)
    print(f"Exported {len(u)} unique text cases ({len(c)} total experimental rows).")

def apply(cases,review,out):
    c=pd.read_csv(cases,keep_default_na=False); r=pd.read_csv(review,keep_default_na=False)
    c["review_id"]=keys(c)
    assert r.review_id.is_unique and set(r.review_id)==set(c.review_id)
    assert (r.review_id==keys(r)).all(),"Text changed; regenerate and re-review new family."
    assert (r.review_status.str.strip().str.lower()=="accepted").all(),"Every review row must be accepted; revise disputed families first."
    r["reviewed_binary_risk"]=pd.to_numeric(r.reviewed_binary_risk,errors="raise")
    ix=r.set_index("review_id")
    reviewed=c.review_id.map(ix.reviewed_binary_risk)
    assert (reviewed==c.proposed_binary_risk).all(),"Reviewer disagrees with proposed labels; revise family first."
    c["review_status"]="accepted";c["reviewed_binary_risk"]=reviewed.astype(int)
    c["review_notes"]=c.review_id.map(ix.review_notes)
    c.drop(columns="review_id").to_csv(out,index=False)
    print(f"Wrote {len(c)} reviewed rows to {out}.")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cases",type=Path,default=Path(__file__).resolve().parent/"counterfactual_review.csv")
    p.add_argument("--review",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    if a.review:apply(a.cases,a.review,a.out)
    else:export(a.cases,a.out)
