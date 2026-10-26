"""Administration-mode check for the tables: the UPSIT taken in clinic vs remotely.

C3, where the panel was developed, took the UPSIT mostly remotely (91%); C1 and
C2, where it is evaluated, almost entirely in clinic. Here the headline panels
and the 40-item test are scored separately by administration mode.

Mode is entangled with recruitment arm in C3: every PPMI-labelled healthy
control was tested in clinic, and every remote participant is from the
hyposmia arm. So "clinic vs remote" in C3 also compares two different
populations; the participants enrolled as healthy controls are reported as a
separate stratum. Clinic cells are small; intervals are reported so that the
reader can see how little they can resolve.

Evaluated on the main Validation set (never used to choose items or cut-offs), and
on C1 and C2 as a whole. Panel lengths: run_all.sh's HEADLINE (9 and 13).

Inputs: results/summary_saa_c3.csv, data/.
run_all.sh (step 5): python mode_check.py

Output: results/mode_check.csv, per panel x stratum: sens, spec and
AUC with CIs, for the panel and the 40-item test, and the AUC loss with DeLong p.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths  # noqa: E402
import inference_ci_paired as B  # noqa: E402
from replicate_robustness import auc_ci, cols, yarr  # noqa: E402
from data_access import load_data  # noqa: E402

RES = paths.RESULTS
TOTAL = "UPSIT_TOTAL-CORRECT"
# Panel lengths analysed in detail, from the HEADLINE environment variable that run_all.sh exports.
KS = tuple(int(k) for k in os.environ.get("HEADLINE", "").split()) or \
    (9, 13)


def clinical_pred(df):
    return pd.to_numeric(df["hyposmia"], errors="coerce").fillna(0).astype(int).to_numpy()


def cutoff_pred(df, items, cm, cf):
    s = df[cols(items)].sum(1).to_numpy(float)
    return np.where(B.male_mask(df), s <= cm, s <= cf).astype(int)


def block(df, items, cm, cf):
    """Sensitivity, specificity and AUC for panel and 40-item on one data set."""
    y, male = yarr(df), B.male_mask(df)
    out = {"n": len(df), "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum())}
    for name, pred, score in [
        ("panel", cutoff_pred(df, items, cm, cf), -df[cols(items)].sum(1).to_numpy(float)),
        ("full", clinical_pred(df), -pd.to_numeric(df[TOTAL]).to_numpy(float)),
    ]:
        m = B.metric_set(y, pred, male)
        a = auc_ci(y, score)
        _, sl, sh = B.wilson(m["tp"], m["tp"] + m["fn"])
        _, pl, ph = B.wilson(m["tn"], m["tn"] + m["fp"])
        out.update({f"{name}_sens": m["sensitivity"], f"{name}_sens_lo": sl, f"{name}_sens_hi": sh,
                    f"{name}_spec": m["specificity"], f"{name}_spec_lo": pl, f"{name}_spec_hi": ph,
                    f"{name}_auc": a[0], f"{name}_auc_lo": a[1], f"{name}_auc_hi": a[2]})
    out["sens_loss"] = out["full_sens"] - out["panel_sens"]
    out["spec_loss"] = out["full_spec"] - out["panel_spec"]
    out["auc_loss"] = out["full_auc"] - out["panel_auc"]
    if len(np.unique(y)) == 2:
        dl = B.delong_test(y, -df[cols(items)].sum(1).to_numpy(float),
                           -pd.to_numeric(df[TOTAL]).to_numpy(float))
        out["auc_loss_p"] = dl["p"]
    return out


def strata(df):
    mode = df["upsit_mode"].astype(str)
    return {
        "all": np.ones(len(df), bool),
        "clinic": (mode == "Clinical Site").to_numpy(),
        "remote": (mode == "Remote").to_numpy(),
        "enrolled as healthy controls (all clinic)": df["cohortdef"].eq("Healthy Control").to_numpy(),
    }


def main():
    summ = pd.read_csv(RES / "summary_saa_c3.csv")
    main_val = load_data("c3_develop_test")
    ext = {"C1_PD": load_data("c1_pd_eval"), "C2_iRBD": load_data("c2_irbd_eval")}

    # ── mode check on the main Validation set ────────────────────────────────
    rows = []
    for k in KS:
        r = summ[summ.n_items == k].iloc[0]
        for name, sel in strata(main_val).items():
            d = main_val[sel]
            if d.empty:
                continue
            rows.append(dict(n_items=k, cohort="C3_validation", stratum=name,
                             **block(d, r["items"], r.cutoff_male, r.cutoff_female)))
        for cohort, d in ext.items():
            rows.append(dict(n_items=k, cohort=cohort, stratum="all",
                             **block(d, r["items"], r.cutoff_male, r.cutoff_female)))
    mode_main = pd.DataFrame(rows)
    mode_main.to_csv(RES / "mode_check.csv", index=False)

    # ── printed report ───────────────────────────────────────────────────────
    pd.set_option("display.width", 220)
    print("MODE CHECK — main Validation set, headline panels")
    show = ["n_items", "cohort", "stratum", "n_pos", "n_neg", "panel_auc", "panel_auc_lo", "panel_auc_hi",
            "full_auc", "auc_loss", "panel_sens", "panel_spec", "full_sens", "full_spec"]
    print(mode_main[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
