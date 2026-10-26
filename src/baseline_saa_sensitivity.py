"""Sensitivity of the headline results to how each participant's SAA status is taken.

The pipeline gives every participant the SAA result of their baseline (BL) visit; for
participants with no definitive BL result it back-fills the first later definitive
result (prepare_ppmi_data.py, _propagate_saa_to_blsc), and where a participant has both
a positive and a negative BL run it keeps the first one in the file. This script re-runs
the headline comparison under four scenarios:

    main analysis   the analysis as reported
    A               strictly baseline: drop participants whose SAA was back-filled
    B               reverse the status of participants with discordant BL runs
    A+B             both

For each scenario the cut-offs of the 9- and 13-odour panels are re-fitted on the
(modified) balanced Discovery subset with the trainer's own rule, and the panels are
evaluated in Validation, iRBD and PD, with the AUC loss against the 40-item UPSIT
(DeLong). The GA itself is not re-run.

Inputs: data/ (analysis datasets, split registry), results/summary_saa_c3.csv and the
raw PPMI SAA file.

    python baseline_saa_sensitivity.py      (run_all.sh step 6)

writes results/baseline_saa_sensitivity.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from genetic_algorithm import best_cutoffs  # noqa: E402
from inference_ci_paired import delong_test  # noqa: E402

import paths  # noqa: E402

DATA, RES = paths.DATA, paths.RESULTS   # analysis datasets / main results (run_all.sh steps 2-4)
OUT = paths.RESULTS
RAW_SAA = paths.raw_file("SAA_Biospecimen_Analysis_Results")
ARMS = {"Discovery (balanced)": "upsit_c123r_c3_develop_train.csv",
        "Validation": "upsit_c123r_c3_develop_test.csv",
        "iRBD": "upsit_c123r_c2_irbd_eval.csv",
        "PD": "upsit_c123r_c1_pd_eval.csv"}
Y, SEX = "SAA_SAA-Status-bin", "DEMO_SEX"
item = lambda i: f"UPSIT_SCENT-{int(i):02d}-CORRECT"


def saa_flags(patnos) -> tuple[set, set]:
    raw = pd.read_csv(RAW_SAA, usecols=["PATNO", "CLINICAL_EVENT", "SAA_Status"], low_memory=False)
    bl = raw[raw.PATNO.isin(patnos) & (raw.CLINICAL_EVENT == "BL")
             & raw.SAA_Status.isin(["Positive", "Negative"])]
    backfilled = set(patnos) - set(bl.PATNO)
    n_status = bl.groupby("PATNO").SAA_Status.nunique()
    discordant = set(n_status[n_status > 1].index)
    return backfilled, discordant


def modify(df, drop, flip):
    d = df[~df.PATNO.isin(drop)].copy()
    m = d.PATNO.isin(flip)
    d.loc[m, Y] = 1 - d.loc[m, Y]
    return d


def fit_cutoffs(d, items):
    X = d[[item(i) for i in items]].to_numpy(float)
    _, _, cM, cF = best_cutoffs(X, d[Y].astype(int).to_numpy(), d[SEX].to_numpy())
    return int(cM), int(cF)


def evaluate(d, pred):
    y = d[Y].astype(int).to_numpy()
    male = (d[SEX] == 1).to_numpy()
    tp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 1)).sum())
    tn, fp = int(((pred == 0) & (y == 0)).sum()), int(((pred == 1) & (y == 0)).sum())
    bas = [((pred[g & (y == 1)] == 1).mean() + (pred[g & (y == 0)] == 0).mean()) / 2 for g in (male, ~male)]
    return dict(n=len(y), n_pos=int(y.sum()), se=tp / (tp + fn), sp=tn / (tn + fp),
                bacc_sexmacro=float(np.mean(bas)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    arms = {k: pd.read_csv(DATA / v) for k, v in ARMS.items()}
    reg = pd.read_csv(DATA / "split_registry_c123r.csv")
    backfilled, discordant = saa_flags(reg.PATNO)
    print(f"back-filled SAA: {len(backfilled)}; discordant BL runs: {len(discordant)}")

    summary = pd.read_csv(RES / "summary_saa_c3.csv", dtype={"items": str})
    scenarios = {"main analysis": (set(), set()), "A: strictly baseline": (backfilled, set()),
                 "B: discordant reversed": (set(), discordant), "A+B": (backfilled, discordant)}
    rows = []
    for name, (drop, flip) in scenarios.items():
        A = {k: modify(v, drop, flip) for k, v in arms.items()}
        for length in (9, 13):
            items = [int(i) for i in summary.loc[summary.n_items == length, "items"].iloc[0].split()]
            cM, cF = fit_cutoffs(A["Discovery (balanced)"], items)
            for cohort in ("Validation", "iRBD", "PD"):
                d = A[cohort]
                s_panel = d[[item(i) for i in items]].sum(1).to_numpy(float)
                s_full = d["UPSIT_TOTAL-CORRECT"].to_numpy(float)
                male = (d[SEX] == 1).to_numpy()
                p_panel = np.where(male, s_panel <= cM, s_panel <= cF).astype(int)
                dl = delong_test(d[Y].astype(int).to_numpy(), -s_panel, -s_full)
                rows.append(dict(scenario=name, panel_length=length, cohort=cohort, test=f"{length} odours",
                                 cutoff_male=cM, cutoff_female=cF, **evaluate(d, p_panel),
                                 auc=dl["auc_a"], auc_loss=-dl["diff"], auc_loss_ci_low=-dl["ci_high"],
                                 auc_loss_ci_high=-dl["ci_low"], p_delong=dl["p"]))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "baseline_saa_sensitivity.csv", index=False)
    print(out.drop(columns=["test", "n_pos"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
