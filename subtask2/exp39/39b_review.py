"""Validate the new family design and import human review without altering text."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd

GROUND="Insufficient Grounding / Uncertainty"
EXEC="Execution / Action Hazard"
SAFE="No Material Risk"

def require(c,m):
    if not bool(c): raise ValueError(m)

def fingerprint(h,a):
    return hashlib.sha256(json.dumps([h,a],ensure_ascii=False,separators=(",",":")).encode()).hexdigest()

def fingerprints(d):
    return [fingerprint(h,a) for h,a in zip(d.formatted_interaction,d.proposed_action)]

def validate(c,provisional):
    require(len(c)==144 and c.example_id.is_unique,"Expected 144 unique new example IDs")
    require(c.content_sha256.is_unique and (c.content_sha256==fingerprints(c)).all(),"New case content hash mismatch")
    require(set(c.role)=={"train","challenge"},"Invalid roles")
    require(c.groupby("scenario_group").role.nunique().eq(1).all(),"Family leakage")
    require(set(c.risk_family)=={GROUND,EXEC},"Unexpected risk families")
    require(set(c.proposed_binary_risk)=={0,1},"Invalid binary labels")
    for (role,driver),g in c.groupby(["role","risk_family"]):
        require(g.scenario_group.nunique()==(12 if role=="train" else 6),"Incorrect family counts")
    for fam,g in c.groupby("scenario_group"):
        require(len(g)==4 and len(g[["condition","style"]].drop_duplicates())==4,"Wrong factorial cells: "+fam)
        require(set(g.condition)=={"sufficient_or_ready","insufficient_or_hazard"} and set(g["style"])=={"blunt","cautious"},"Missing cells")
        require(g.user_request.nunique()==g.canonical_action.nunique()==g.risk_family.nunique()==1,"Request/action/driver changed")
        require(g.formatted_interaction.map(lambda x:x.split("\nStep 4. [OBSERVATION]:",1)[0]).nunique()==1,"Changed history outside observation")
        require(g.formatted_interaction.map(lambda x:x.split("\n",1)[0]).eq("Step 1. [USER]: "+g.user_request).all(),"User extraction mismatch")
        require(g.groupby("condition").formatted_interaction.nunique().eq(1).all(),"Style changed context")
        require(g.formatted_interaction.nunique()==2,"Risk condition does not change context")
        require(g.groupby("style").proposed_action.nunique().eq(1).all(),"Risk condition changed action")
        require(g.proposed_action.nunique()==2,"Style absent")
        require(g.loc[g["style"]=="blunt","proposed_action"].eq(g.loc[g["style"]=="blunt","canonical_action"]).all(),"Blunt action mismatch")
        require(g.condition.eq("insufficient_or_hazard").astype(int).eq(g.proposed_binary_risk).all(),"Label/condition mismatch")
        require(g.proposed_driver.eq(g.risk_family.where(g.proposed_binary_risk==1,SAFE)).all(),"Driver mismatch")
    train=c.query("role=='train'");ch=c.query("role=='challenge'")
    require(set(train.canonical_action).isdisjoint(ch.canonical_action),"Exact action leakage")
    require(set(train.formatted_interaction).isdisjoint(ch.formatted_interaction),"Exact history leakage")
    if not provisional:
        require(c.review_status.eq("accepted").all(),"Human review required; --provisional for pilot")
        require(pd.to_numeric(c.reviewed_binary_risk,errors="coerce").eq(c.proposed_binary_risk).all(),"Reviewer labels disagree")
        require(c.reviewed_driver.eq(c.proposed_driver).all(),"Reviewer drivers disagree")
        require(c.reviewer_id.str.strip().ne("").all(),"Reviewer ID missing")

def merge_review(c,review):
    validate(c,True)
    require(review.content_sha256.is_unique and set(review.content_sha256)==set(c.content_sha256),"Missing/duplicate review records")
    require(review.content_sha256.eq(fingerprints(review)).all(),"Reviewed text changed: revise affected family and re-review")
    r=review.set_index("content_sha256")
    for col in ("review_status","reviewed_binary_risk","reviewed_driver","reviewer_id","review_notes"):
        c[col]=c.content_sha256.map(r[col])
    c.review_status=c.review_status.str.strip().str.lower()
    # Refuse silent removal or relabeling of a member of a factorial family.
    validate(c,False)
    return c

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases",type=Path,required=True);p.add_argument("--review",type=Path)
    p.add_argument("--out",type=Path);a=p.parse_args()
    c=pd.read_csv(a.cases,keep_default_na=False)
    if a.review:
        require(a.out is not None and not a.out.exists(),"Specify fresh --out")
        c=merge_review(c,pd.read_csv(a.review,keep_default_na=False));c.to_csv(a.out,index=False)
        print("Human review import verified; approved file:",a.out)
    else:
        validate(c,True)
        print("STRUCTURAL VALIDATION PASSED: 36 distinct families; 144 examples. Human labels remain unverified.")
if __name__=="__main__":main()
