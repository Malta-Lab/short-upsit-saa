"""AUC loss across the 60 repeated-split replicates, and AUC in the normosmic and
hyposmic strata.

AUC loss across partitions
    Each headline panel rests on one partition. Here every replicate's winning
    panel of each length (results/repeated_splits/split*.csv, repeated_splits.py) is
    compared with the 40-item total on that replicate's own held-out set and on C1
    and C2. The replicate's Discovery / Validation sets are rebuilt deterministically
    from its split seed, with the same functions as repeated_splits.py. Reported per
    length: median AUC loss and IQR.

Normosmic and hyposmic strata (main split)
    Does the panel separate SAA+ from SAA- among people whose smell is normal?
    AUC with DeLong CI within the normosmic and hyposmic strata of Validation, C1 and
    C2 for the headline panels and the 40-item total, compared by DeLong.
    Sensitivity of the 40-item rule is 0 by definition among normosmics, so AUC is
    the metric.

run_all.sh (step 5): python replicate_robustness.py --headline 9 13

Outputs (results/)
    auc_loss_by_replicate.csv, auc_loss_summary.csv, normosmic_auc.csv
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths  # noqa: E402
import inference_ci_paired as B  # noqa: E402
import repeated_splits as RS  # noqa: E402
from data_access import load_data  # noqa: E402

RES = paths.RESULTS
TARGET = "SAA_SAA-Status-bin"
SEX = "DEMO_SEX"
TOTAL = "UPSIT_TOTAL-CORRECT"
SPLIT_SEED_BASE, VAL_FRAC, BAL_SEED = 1000, 0.4, 42   # as run_all.sh passes to repeated_splits.py


# ── helpers ───────────────────────────────────────────────────────────────────

def cols(items: str) -> list[str]:
    return [f"UPSIT_SCENT-{i}-CORRECT" for i in str(items).split()]


def yarr(df):
    return pd.to_numeric(df[TARGET]).astype(int).to_numpy()


def auc_ci(y, s):
    """Single AUC with DeLong 95% CI; s oriented so higher = more likely positive."""
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return (np.nan, np.nan, np.nan)
    order = np.argsort(-y, kind="mergesort")
    m = int((y == 1).sum())
    aucs, cov = B._fast_delong(np.asarray(s, float)[order][None, :], m)
    se = float(np.sqrt(max(cov[0, 0], 0)))
    a = float(aucs[0])
    return (a, a - 1.96 * se, a + 1.96 * se)


class Splits:
    """Reconstruct each replicate's balanced Discovery and held-out sets."""

    def __init__(self):
        self.c3 = RS.load_c3_all()
        self.cache = {}

    def get(self, split_id):
        if split_id not in self.cache:
            sp = RS.split_c3(self.c3, VAL_FRAC, SPLIT_SEED_BASE + split_id)
            disc = RS.balance(self.c3[sp == "discovery"], BAL_SEED)
            val = self.c3[sp == "validation"]
            self.cache[split_id] = (disc, val)
        return self.cache[split_id]


# ── AUC loss across partitions ─────────────────────────────────

def auc_loss_across_splits(reps, S, ext):
    rows = []
    for _, r in reps.iterrows():
        _disc, val = S.get(int(r.split))
        c = cols(r["items"])
        for label, df in [("val", val), *ext.items()]:
            y = yarr(df)
            dl = B.delong_test(y, -df[c].sum(1).to_numpy(float),
                               -pd.to_numeric(df[TOTAL]).to_numpy(float))
            rows.append(dict(split=r.split, seed=r.seed, n_items=r.n_items, arm=label,
                             auc_panel=dl["auc_a"], auc_full=dl["auc_b"], loss=-dl["diff"]))
    d = pd.DataFrame(rows)
    summ = (d.groupby(["arm", "n_items"])
              .agg(n=("loss", "size"), loss_median=("loss", "median"),
                   loss_q25=("loss", lambda v: v.quantile(.25)),
                   loss_q75=("loss", lambda v: v.quantile(.75)),
                   auc_panel_median=("auc_panel", "median"),
                   auc_full_median=("auc_full", "median"))
              .reset_index())
    return d, summ


# ── normosmic and hyposmic strata ─────────────────────────────────────────

def normosmic_auc(summ, ext, ks):
    rows = []
    cohorts = {"C3_validation": load_data("c3_develop_test"), **ext}
    for k in ks:
        row = summ[summ.n_items == k].iloc[0]
        c = cols(row["items"])
        for cohort, df in cohorts.items():
            for stratum, sel in [("normosmic", df["hyposmia"] == 0),
                                 ("hyposmic", df["hyposmia"] == 1), ("all", df["hyposmia"].notna())]:
                d = df[sel]
                y = yarr(d)
                sp = -d[c].sum(1).to_numpy(float)
                st = -pd.to_numeric(d[TOTAL]).to_numpy(float)
                ap, apl, aph = auc_ci(y, sp)
                af, afl, afh = auc_ci(y, st)
                dl = B.delong_test(y, sp, st)
                rows.append(dict(n_items=k, cohort=cohort, stratum=stratum, n=len(d),
                                 n_pos=int((y == 1).sum()), n_neg=int((y == 0).sum()),
                                 auc_panel=ap, auc_panel_lo=apl, auc_panel_hi=aph,
                                 auc_full=af, auc_full_lo=afl, auc_full_hi=afh,
                                 panel_minus_full=dl["diff"], p_delong=dl["p"]))
    return pd.DataFrame(rows)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--headline", type=int, nargs="+", default=[9, 13],
                    help="test lengths analysed in the normosmic and hyposmic strata")
    args = ap.parse_args()

    reps = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(RES / "repeated_splits" / "split*.csv")))],
                     ignore_index=True)
    summ = pd.read_csv(RES / "summary_saa_c3.csv")
    S = Splits()
    ext = {"C1_PD": load_data("c1_pd_eval"), "C2_iRBD": load_data("c2_irbd_eval")}
    print(f"{len(reps)} replicate winners from {reps.split.nunique()} splits x {reps.seed.nunique()} seeds")

    d, s = auc_loss_across_splits(reps, S, ext)
    d.to_csv(RES / "auc_loss_by_replicate.csv", index=False)
    s.to_csv(RES / "auc_loss_summary.csv", index=False)
    print("\nAUC loss vs 40-item across replicates (lengths with >=20 replicates)")
    for arm in ["val", "C1_PD", "C2_iRBD"]:
        x = s[(s.arm == arm) & (s.n >= 20)]
        print(f"\n  {arm}")
        print(x[["n_items", "n", "loss_median", "loss_q25", "loss_q75"]].round(3).to_string(index=False))

    fixed = normosmic_auc(summ, ext, args.headline)
    fixed.to_csv(RES / "normosmic_auc.csv", index=False)
    print("\nAUC within smell strata (headline panels)")
    print(fixed[["n_items", "cohort", "stratum", "n_pos", "n_neg", "auc_panel",
                 "auc_panel_lo", "auc_panel_hi", "auc_full",
                 "panel_minus_full", "p_delong"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
