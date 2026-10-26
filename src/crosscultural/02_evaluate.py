"""Internationally portable test, step 2: choose and evaluate the portable panel.

From the constrained GA fronts (crosscultural/pareto_constrained.csv), the best panel of
each length is taken on Discovery balanced accuracy (ties broken by the number of seeds
that found it). The 9-odour portable panel is then evaluated in Discovery, Validation,
iRBD and PD with the same metrics as the main analysis (Wilson CIs for sensitivity and
specificity, stratified bootstrap CIs for balanced accuracy, PPV and NPV) and compared
with the headline 9-odour panel (the best 9-odour test in results/summary_saa_c3.csv)
by DeLong's test.

Outputs (crosscultural/): constrained_best_per_length.csv, constrained_evaluation.csv.

    python crosscultural/02_evaluate.py      (run_all.sh step 6)
"""
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths
from odour_names import NAMES
R = str(paths.DATA) + "/"
CC = str(paths.CROSSCULTURAL) + "/"
ARMS={"Discovery":"c3_develop_train","Validation":"c3_develop_test","iRBD":"c2_irbd_eval","PD":"c1_pd_eval"}
arms={k:pd.read_csv(R+f"upsit_c123r_{v}.csv") for k,v in ARMS.items()}
# Headline 9-odour panel and its male/female cut-offs: the genetic algorithm's best
# 9-odour test in results/summary_saa_c3.csv (read as inference_ci_paired.py does).
_summ=pd.read_csv(paths.RESULTS/"summary_saa_c3.csv"); _row=_summ[_summ["n_items"]==9]
if _row.empty: raise SystemExit(f"no 9-item panel in {paths.RESULTS/'summary_saa_c3.csv'}")
_row=_row.iloc[0]
MAIN=str(_row["items"]).split(); MAIN_CUT=(int(_row["cutoff_male"]),int(_row["cutoff_female"]))

def ba(y,p): return (p[y==1].mean()+1-p[y==0].mean())/2
def wilson(k,n,a=0.05):
    z=stats.norm.ppf(1-a/2); p=k/n; d=1+z*z/n
    c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,c-h),min(1,c+h)
def score(d,items): return d[[f"UPSIT_SCENT-{i}-CORRECT" for i in items]].sum(1).to_numpy(float)
def metrics(d,items,cm,cf):
    s=score(d,items); y=d["SAA_SAA-Status-bin"].astype(int).to_numpy(); m=(d.DEMO_SEX==1).to_numpy()
    pred=np.where(m,s<=cm,s<=cf).astype(int)
    tp=int(((y==1)&(pred==1)).sum()); fn=int(((y==1)&(pred==0)).sum())
    tn=int(((y==0)&(pred==0)).sum()); fp=int(((y==0)&(pred==1)).sum())
    return dict(BA=np.mean([ba(y[g],pred[g]) for g in (m,~m)]),Se=tp/(tp+fn),Sp=tn/(tn+fp),
                PPV=tp/(tp+fp),NPV=tn/(tn+fn),AUC=roc_auc_score(y,-s),tp=tp,fn=fn,tn=tn,fp=fp,
                y=y,male=m,pred=pred,s=s)
def boot_ci(d,items,cm,cf,keys=("BA","PPV","NPV"),n=2000,seed=42):
    s=score(d,items); y=d["SAA_SAA-Status-bin"].astype(int).to_numpy(); m=(d.DEMO_SEX==1).to_numpy()
    pred=np.where(m,s<=cm,s<=cf).astype(int); rng=np.random.default_rng(seed)
    groups=[np.where((y==c)&(m==sx))[0] for c in (0,1) for sx in (True,False)]
    groups=[g for g in groups if len(g)]
    acc={k:np.empty(n) for k in keys}
    for b in range(n):
        t=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        yy,pp,mm=y[t],pred[t],m[t]
        acc["BA"][b]=np.nanmean([ba(yy[g],pp[g]) for g in (mm,~mm)])
        acc["PPV"][b]=yy[pp==1].mean() if (pp==1).any() else np.nan
        acc["NPV"][b]=1-yy[pp==0].mean() if (pp==0).any() else np.nan
    return {k:(np.nanpercentile(v,2.5),np.nanpercentile(v,97.5)) for k,v in acc.items()}
def auc_V(y,s):
    pos,neg=s[y==1],s[y==0]; m,n=len(pos),len(neg)
    M=(pos[:,None]>neg[None,:]).astype(float)+0.5*(pos[:,None]==neg[None,:])
    return M.mean(),M.mean(axis=1),M.mean(axis=0),m,n
def delong(y,sa,sb):
    a1,V10a,V01a,m,n=auc_V(y,sa); a2,V10b,V01b,_,_=auc_V(y,sb)
    S=np.cov(np.vstack([V10a,V10b]),ddof=1)/m+np.cov(np.vstack([V01a,V01b]),ddof=1)/n
    var=S[0,0]+S[1,1]-2*S[0,1]; dd=a1-a2; se=np.sqrt(var); z=stats.norm.ppf(0.975)
    return a1,a2,dd,dd-z*se,dd+z*se,2*(1-stats.norm.cdf(abs(dd/se)))

front=pd.read_csv(CC+"pareto_constrained.csv").drop_duplicates(["seed","items"])
front["n_seeds"]=front.groupby("items")["seed"].transform("nunique")
best=(front.sort_values(["train_bacc_macro","n_seeds"],ascending=False)
           .groupby("n_items",as_index=False).head(1).sort_values("n_items"))
best["scents"]=best["items"].map(lambda s:", ".join(NAMES[int(i)] for i in s.split()))
best.to_csv(CC+"constrained_best_per_length.csv",index=False)
print("Constrained GA: %d panels on the fronts, %d distinct, lengths %s"
      %(len(front),front["items"].nunique(),sorted(front.n_items.unique())))
print("\nBest panel per length (selected on Discovery):")
print(best[["n_items","items","n_seeds","cutoff_male","cutoff_female","train_bacc_macro","scents"]]
      .to_string(index=False,max_colwidth=70))
r9=best[best.n_items==9].iloc[0]; P9=r9["items"].split(); CM,CF=int(r9.cutoff_male),int(r9.cutoff_female)
print(f"\n=== 9-odour culturally portable panel: {r9.scents}  (cut-offs {CM}/{CF}) ===")
rows=[]
for c,d in arms.items():
    a=metrics(d,P9,CM,CF); b=metrics(d,MAIN,*MAIN_CUT)
    ci=boot_ci(d,P9,CM,CF)
    wse=wilson(a["tp"],a["tp"]+a["fn"]); wsp=wilson(a["tn"],a["tn"]+a["fp"])
    rows.append(dict(cohort=c,n=len(d),BA=a["BA"],BA_lo=ci["BA"][0],BA_hi=ci["BA"][1],
        Se=a["Se"],Se_lo=wse[0],Se_hi=wse[1],Sp=a["Sp"],Sp_lo=wsp[0],Sp_hi=wsp[1],
        PPV=a["PPV"],PPV_lo=ci["PPV"][0],PPV_hi=ci["PPV"][1],
        NPV=a["NPV"],NPV_lo=ci["NPV"][0],NPV_hi=ci["NPV"][1],AUC=a["AUC"],
        main_BA=b["BA"],main_AUC=b["AUC"]))
    y=a["y"]; _,_,dd,lo,hi,p=delong(y,-a["s"],-b["s"])
    rows[-1].update(dAUC_vs_main=dd,dAUC_lo=lo,dAUC_hi=hi,dAUC_p=p)
res=pd.DataFrame(rows); res.to_csv(CC+"constrained_evaluation.csv",index=False)
pd.set_option("display.width",250)
print(res[["cohort","n","BA","Se","Sp","PPV","NPV","AUC","main_BA","main_AUC","dAUC_vs_main","dAUC_p"]].round(3).to_string(index=False))
