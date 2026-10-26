"""Internationally portable test, step 3: is the portable panel's cost stable across splits?

C3 is re-split 30 times with the main stratified 60/40 rule (seeds 1000-1029). In each
re-split an unconstrained and a portable (34-odour) 9-odour panel are selected on the
balanced Discovery set by a greedy start plus 12 random starts, each improved by
single-odour substitutions (used in place of the GA, for cost; on the main split both
methods select the same portable panel), and scored on the held-out set and on the full
iRBD and PD cohorts.

Inputs: data/ (analysis datasets), crosscultural/constrained_evaluation.csv (step 2; the
main split's iRBD AUC advantage). Output: crosscultural/stability.csv. Uses JOBS worker
processes.

    python crosscultural/03_stability.py      (run_all.sh step 6)
"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths
R = str(paths.DATA) + "/"
CC = str(paths.CROSSCULTURAL) + "/"
ITEMS=[f"UPSIT_SCENT-{i:02d}-CORRECT" for i in range(1,41)]
c3=pd.concat([pd.read_csv(R+"upsit_c123r_c3_develop_train_full.csv"),
              pd.read_csv(R+"upsit_c123r_c3_develop_test.csv")],ignore_index=True)
EXCL={2,13,20,22,25,35}                      # chosen a priori: North-American confectionery and food odours
ALLOW=[i for i in range(40) if (i+1) not in EXCL]
ALL=list(range(40))
def abin(a): return pd.cut(pd.to_numeric(a,errors="coerce"),bins=[-np.inf,49,59,69,79,np.inf],
                           labels=["<50","50-59","60-69","70-79","80+"])
def split(df,seed):
    st=(df["SAA_SAA-Status-bin"].astype("Int64").astype(str)+"|"+df.DEMO_SEX.astype("Int64").astype(str)
        +"|"+abin(df["AGE_AGE-AT-VISIT"]).astype(str)+"|"+df.upsit_mode.astype(str))
    rng=np.random.default_rng(seed); val=set()
    for _,idx in st.groupby(st,sort=True):
        p=rng.permutation(idx.index.to_numpy()); n=len(p)
        k=int(rng.random()<0.4) if n==1 else max(1,min(int(round(n*0.4)),n-1))
        val.update(p[:k])
    return df.index.isin(list(val))
def balance(df,seed=42):
    d=df.copy(); d["_b"]=abin(d["AGE_AGE-AT-VISIT"]).astype(str); keep=[]
    for _,g in d.groupby(["DEMO_SEX","_b"],observed=True):
        p=g[g["SAA_SAA-Status-bin"]==1]; n=g[g["SAA_SAA-Status-bin"]==0]; k=min(len(p),len(n))
        if k: keep += [p.sample(k,random_state=seed),n.sample(k,random_state=seed)]
    return pd.concat(keep)
def ba(y,p): return (p[y==1].mean()+1-p[y==0].mean())/2
def mk(df):
    return df[ITEMS].to_numpy(float), df["SAA_SAA-Status-bin"].astype(int).to_numpy(), (df.DEMO_SEX==1).to_numpy()
def fit(X,y,m,idx):
    s=X[:,idx].sum(1); best=[0,0]; cut=[0,0]
    for gi,g in enumerate((m,~m)):
        for c in range(len(idx)+1):
            b=ba(y[g],(s[g]<=c).astype(int))
            if b>best[gi]: best[gi],cut[gi]=b,c
    return (best[0]+best[1])/2,cut[0],cut[1]
def search(X,y,m,allowed,k=9,restarts=12,seed=0):
    rng=np.random.default_rng(seed); best=None; starts=[]
    cur=[]
    for _ in range(k):
        cur=sorted(cur+[max((j for j in allowed if j not in cur),key=lambda j: fit(X,y,m,sorted(cur+[j]))[0])])
    starts.append(cur)
    for _ in range(restarts): starts.append(sorted(rng.choice(allowed,k,replace=False).tolist()))
    for st in starts:
        cur=list(st); sc=fit(X,y,m,cur)[0]; imp=True
        while imp:
            imp=False
            for pos in range(k):
                for j in allowed:
                    if j in cur: continue
                    t=sorted(cur[:pos]+cur[pos+1:]+[j]); s2=fit(X,y,m,t)[0]
                    if s2>sc+1e-12: cur,sc,imp=t,s2,True
        if best is None or sc>best[0]+1e-12: best=(sc,list(cur))
    return best
EV={"irbd":mk(pd.read_csv(R+"upsit_c123r_c2_irbd_eval.csv")),
    "pd":mk(pd.read_csv(R+"upsit_c123r_c1_pd_eval.csv"))}
def score(X,y,m,panel,cm,cf):
    s=X[:,panel].sum(1); pred=np.where(m,s<=cm,s<=cf).astype(int)
    return np.mean([ba(y[g],pred[g]) for g in (m,~m)]),roc_auc_score(y,-s)
def one(sp):
    vmask=split(c3,1000+sp); disc,val=c3[~vmask],c3[vmask]
    Xd,yd,md=mk(balance(disc)); Xv,yv,mv=mk(val); out=[]
    for lab,allowed in (("unconstrained",ALL),("culture-constrained",ALLOW)):
        sc,panel=search(Xd,yd,md,allowed,seed=sp); _,cm,cf=fit(Xd,yd,md,panel)
        r=dict(split=sp,arm=lab,disc=sc,items=" ".join(f"{i+1:02d}" for i in panel),cutoff_male=cm,cutoff_female=cf)
        r["val"],r["val_auc"]=score(Xv,yv,mv,panel,cm,cf)
        for k,(X,y,m) in EV.items():
            r[k+"_bacc"],r[k+"_auc"]=score(X,y,m,panel,cm,cf)
        out.append(r)
    return out
if __name__=="__main__":
    os.makedirs(CC,exist_ok=True)
    with Pool(int(os.environ.get("JOBS",8))) as p:
        d=pd.DataFrame([r for res in p.map(one,range(30)) for r in res])
    d.to_csv(CC+"stability.csv",index=False)
    w={c:d.pivot(index="split",columns="arm",values=c) for c in ("disc","val","val_auc","irbd_bacc","irbd_auc","pd_bacc","pd_auc")}
    print("portable minus unconstrained, 30 re-splits of the control cohort (9-odour panels):")
    for c in ("disc","val_auc","val","irbd_auc","irbd_bacc","pd_auc","pd_bacc"):
        x=w[c]["culture-constrained"]-w[c]["unconstrained"]
        print(f"  {c:9s} median {x.median():+.4f} (IQR {x.quantile(.25):+.4f} to {x.quantile(.75):+.4f}); "
              f"portable better {int((x>1e-12).sum())}/30, worse {int((x<-1e-12).sum())}")
    # The main split's iRBD AUC advantage (portable minus headline), at full precision from
    # step 2; make_tables.py's S14 note uses the same value.
    main_adv=pd.read_csv(CC+"constrained_evaluation.csv").set_index("cohort").loc["iRBD","dAUC_vs_main"]
    x=w["irbd_auc"]["culture-constrained"]-w["irbd_auc"]["unconstrained"]
    print(f"  re-splits with an iRBD AUC advantage >= the main split's {main_adv:+.3f}: {int((x>=main_adv).sum())}/30")
