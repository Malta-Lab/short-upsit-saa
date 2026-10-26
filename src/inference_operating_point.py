"""Re-evaluate the best panels under alternative cut-off rules (operating point and
age adjustment).

The item sets are FIXED (taken from summary_saa_c3.csv); only the rule that turns a
panel score into a positive / negative call changes. Everything is fitted on C3
Discovery and applied unchanged to Validation, C1 and C2.

Cut-off rules for the panel
---------------------------
    ga         the cut-offs stored with the panel (sex-specific, chosen by the GA to
               maximise balanced accuracy): the rule of the main analysis.
    sens       sex-specific integer cut-offs set to the smallest value giving
               Discovery sensitivity >= TARGET_SENS in each sex. The operating
               point becomes a design decision rather than wherever balanced
               accuracy happens to peak.
    age        age-adjusted: the panel score is standardised against Discovery
               assay-negative participants (per sex, linear in age), giving a
               z-score; sex-specific z thresholds maximise Discovery balanced
               accuracy. Mirrors how the percentile norms age-adjust the 40-item test.
    age_sens   both: age-adjusted z-score with thresholds set to the target
               sensitivity in each sex.

Target sensitivity 0.85: fixing the panel at a pre-set Discovery sensitivity turns
the sensitivity/specificity comparison into "specificity at a given sensitivity",
a question that can be stated a priori.

Reported per cohort: sensitivity and specificity (with Wilson intervals) and balanced
accuracy (mean of the male and female values).

Input: OUTPUT_DIR/results/summary_saa_c3.csv and the analysis datasets in OUTPUT_DIR/data.
Output: OUTPUT_DIR/results/operating_point_results.csv, one row per
(length, rule, cohort).

run_all.sh step 4:
    python src/inference_operating_point.py --n-items 9 13
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import paths  # noqa: E402

import inference_ci_paired as B  # noqa: E402
from data_access import load_data  # noqa: E402

RESULTS = paths.RESULTS
AGE = "AGE_AGE-AT-VISIT"
DISCOVERY = "c3_develop_train"
EVAL = {"C3_validation": "c3_develop_test",
        "C1_PD": "c1_pd_eval",
        "C2_iRBD": "c2_irbd_eval"}
RULES = ["ga", "sens", "age", "age_sens"]
TARGET_SENS = 0.85   # Discovery sensitivity for the 'sens' and 'age_sens' rules


def fit_agenorm(raw, age, y, male):
    """Per-sex linear norm of score on age, fitted in assay-NEGATIVE participants."""
    params = {}
    for sx, m in (("M", male), ("F", ~male)):
        sel = m & (y == 0) & np.isfinite(age) & np.isfinite(raw)
        X = np.c_[np.ones(sel.sum()), age[sel]]
        beta, *_ = np.linalg.lstsq(X, raw[sel], rcond=None)
        resid = raw[sel] - X @ beta
        params[sx] = (beta, float(resid.std(ddof=2)))
    return params


def apply_agenorm(raw, age, male, params):
    z = np.full(len(raw), np.nan)
    for sx, m in (("M", male), ("F", ~male)):
        beta, sd = params[sx]
        z[m] = (raw[m] - (beta[0] + beta[1] * age[m])) / sd
    return z


def fit_thresholds(s, y, male, mode, target):
    """Sex-specific thresholds; positive if score <= threshold."""
    thr = {}
    for sx, m in (("M", male), ("F", ~male)):
        ss, yy = s[m], y[m]
        cands = np.unique(ss[np.isfinite(ss)])
        if mode == "bacc":
            best_b, best_c = -1.0, None
            for c in cands:
                p = ss <= c
                b = (p[yy == 1].mean() + (~p[yy == 0]).mean()) / 2
                if b > best_b + 1e-12:      # strict: smallest c at the maximum,
                    best_b, best_c = b, c   # same tie-break as the GA
            thr[sx] = best_c
        else:
            ok = [c for c in cands if (ss[yy == 1] <= c).mean() >= target]
            thr[sx] = min(ok)
    return thr


def predict(s, male, thr):
    return np.where(male, s <= thr["M"], s <= thr["F"]).astype(int)


class Rule:
    """A fitted scoring + threshold rule for a panel."""

    def __init__(self, rule, fixed=None):
        self.rule, self.fixed = rule, fixed

    def fit(self, df, items, target):
        y = pd.to_numeric(df[B.TARGET]).astype(int).to_numpy()
        male = B.male_mask(df)
        age = pd.to_numeric(df[AGE], errors="coerce").to_numpy(float)
        raw = B.panel_score(df, items)
        self.norm = None
        if self.rule.startswith("age"):
            self.norm = fit_agenorm(raw, age, y, male)
            s = apply_agenorm(raw, age, male, self.norm)
        else:
            s = raw
        if self.rule == "ga" and self.fixed is not None:
            self.thr = self.fixed
        else:
            mode = "sens" if self.rule.endswith("sens") else "bacc"
            self.thr = fit_thresholds(s, y, male, mode, target)
        return self

    def score(self, df, items):
        raw = B.panel_score(df, items)
        if self.norm is None:
            return raw
        age = pd.to_numeric(df[AGE], errors="coerce").to_numpy(float)
        return apply_agenorm(raw, age, B.male_mask(df), self.norm)

    def predict(self, df, items):
        return predict(self.score(df, items), B.male_mask(df), self.thr)


# ── evaluation ────────────────────────────────────────────────────────────────

def describe(y, pred, male):
    m = B.metric_set(y, pred, male)
    _, sl, sh = B.wilson(m["tp"], m["tp"] + m["fn"])
    _, pl, ph = B.wilson(m["tn"], m["tn"] + m["fp"])
    return dict(sens=m["sensitivity"], sens_lo=sl, sens_hi=sh,
                spec=m["specificity"], spec_lo=pl, spec_hi=ph,
                bacc_sexmacro=m["bacc_sexmacro"])


def run(n_items, rule, target, summ):
    row = summ[summ.n_items == n_items].iloc[0]
    items = str(row["items"]).split()
    fixed = {"M": float(row["cutoff_male"]), "F": float(row["cutoff_female"])}
    panel = Rule(rule, fixed).fit(load_data(DISCOVERY), items, target)

    out = []
    for cohort, key in {"C3_discovery": DISCOVERY, **EVAL}.items():
        df = load_data(key)
        y = pd.to_numeric(df[B.TARGET]).astype(int).to_numpy()
        rec = dict(n_items=n_items, rule=rule, cohort=cohort,
                   n_pos=int((y == 1).sum()), n_neg=int((y == 0).sum()),
                   thr_male=panel.thr["M"], thr_female=panel.thr["F"])
        rec.update(describe(y, panel.predict(df, items), B.male_mask(df)))
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-items", type=int, nargs="+", default=[9, 13])
    args = ap.parse_args()

    summ = pd.read_csv(RESULTS / "summary_saa_c3.csv")
    rows = []
    for n in args.n_items:
        for rule in RULES:
            rows += run(n, rule, TARGET_SENS, summ)
            print(f"done: {n} items, rule={rule}", flush=True)
    res = pd.DataFrame(rows)
    out = RESULTS / "operating_point_results.csv"
    res.to_csv(out, index=False)
    print(f"\nwrote {out}  ({len(res)} rows)")


if __name__ == "__main__":
    main()
