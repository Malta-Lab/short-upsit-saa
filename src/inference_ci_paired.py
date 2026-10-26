"""Confidence intervals and paired panel-vs-40-item comparison for one panel length.

Every reported metric gets an interval, and the panel-vs-40-item contrast is analysed as
PAIRED data (the panel's items are a subset of the 40, taken by the same people) rather
than as two independent columns.

Input: the best panel of length --n-items in OUTPUT_DIR/results/summary_saa_c3.csv
(aggregate_ga_results.py) and the analysis datasets in OUTPUT_DIR/data.
Outputs (OUTPUT_DIR/results; tag = <N>item[_complete]):
    inference_ci_<tag>.csv   one row per (cohort, test, metric)
    paired_<tag>.csv         one row per (cohort, metric), Validation, C1 and C2

run_all.sh step 4 runs, for N in 9 13:
    python src/inference_ci_paired.py --n-items N
    python src/inference_ci_paired.py --n-items N --complete-only

Methods
-------
Sensitivity / specificity
    Wilson score intervals. These are binomial proportions estimated on disjoint
    groups (SAA+ and SAA- respectively), so Wilson is exact-ish and behaves well
    at the small n that matters here (C1 has 45 SAA-negative participants).

Balanced accuracy
    The mean of the male-only and female-only balanced accuracies (the metric the
    GA optimises), with a stratified bootstrap interval.

PPV / NPV
    Bootstrap, since they combine both proportions. NOTE these are observed values
    at each cohort's own SAA prevalence (63% in C3 Validation, 90% in C1, 70% in C2),
    which is not a screening prevalence. They are reported for completeness and should not be
    read as screening performance.

Paired comparison (panel vs 40-item)
    Run separately among SAA+ (sensitivity) and SAA- (specificity), per cohort:
      * McNemar exact test on the discordant cells of the panel-vs-40 classification
        table. Exact binomial rather than chi-square because discordant counts are
        small. This tests whether disagreements favour one test over the other.
      * Paired bootstrap of the difference (panel minus 40-item): resample
        participants within (class x sex) strata, recompute BOTH tests on the same
        resample, take the difference. 2000 replicates by default.
      * DeLong test for the two correlated AUCs. This compares RANKING ability on
        the raw scores and is therefore independent of the cutoff rule -- worth
        keeping distinct from the sens/spec comparison, where the 40-item
        comparator uses a person-specific (age/sex-normed) threshold.

The 40-item comparator
----------------------
The 40-item test positive at or below the 15th age- and sex-specific percentile (PPMI's
UPSIT percentile, Brumm norms). It is NOT fitted on the Discovery cohort, whereas the
panel's items and cut-offs are -- so the comparison favours the panel on Discovery and
is fair on Validation, C1 and C2.

`--complete-only` drops evaluation participants with any imputed (missing) UPSIT item;
Discovery, where the panel was fitted, is then not reported.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import paths  # noqa: E402
from scipy import stats

from data_access import load_data  # noqa: E402

RESULTS = paths.RESULTS
TARGET = "SAA_SAA-Status-bin"
SEX_COL = "DEMO_SEX"
N_BOOT = 2000      # bootstrap replicates
SEED = 42          # bootstrap seed (SEED + 1 for the paired differences)

# Cohort label -> dataset key. C3 discovery is included but flagged: the panel's
# items and cutoffs were chosen there, so its figures are optimistic by construction.
COHORTS = {
    "C3_discovery": ("c3_develop_train", True),
    "C3_validation": ("c3_develop_test", False),
    "C1_PD": ("c1_pd_eval", False),
    "C2_iRBD": ("c2_irbd_eval", False),
}


# ── interval helpers ──────────────────────────────────────────────────────────

def wilson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Wilson score interval for a binomial proportion. Returns (point, lo, hi)."""
    if n == 0:
        return (np.nan, np.nan, np.nan)
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (p, max(0.0, centre - half), min(1.0, centre + half))


# ── prediction rules ──────────────────────────────────────────────────────────

def male_mask(df) -> np.ndarray:
    return (pd.to_numeric(df[SEX_COL], errors="coerce") == 1).to_numpy()


def panel_score(df, items: list[str]) -> np.ndarray:
    cols = [f"UPSIT_SCENT-{i}-CORRECT" for i in items]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"missing item columns: {missing}")
    return df[cols].sum(axis=1).to_numpy(float)


def predict_cutoff(score, male, cut_m, cut_f) -> np.ndarray:
    """score <= cutoff -> predicted SAA-positive (worse smell -> positive)."""
    return np.where(male, score <= cut_m, score <= cut_f).astype(int)


def build_tests(df, panel_items, cut_m, cut_f):
    """Return {name: (prediction, score)} where score is oriented so HIGHER = more
    likely positive (i.e. negated smell score), for AUC."""
    male = male_mask(df)
    s_panel = panel_score(df, panel_items)
    total = pd.to_numeric(df["UPSIT_TOTAL-CORRECT"], errors="coerce").to_numpy(float)
    tests = {
        f"panel_{len(panel_items)}item": (
            predict_cutoff(s_panel, male, cut_m, cut_f), -s_panel),
    }
    # 40-item test at or below the 15th age/sex percentile, precomputed as the `hyposmia` flag.
    pred = pd.to_numeric(df["hyposmia"], errors="coerce").fillna(0).astype(int).to_numpy()
    tests["full_upsit_40item"] = (pred, -total)
    return tests, male


def confusion(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    return tp, fn, tn, fp


def metric_set(y, pred, male) -> dict:
    tp, fn, tn, fp = confusion(y, pred)
    out = {"n": len(y), "n_pos": tp + fn, "n_neg": tn + fp,
           "tp": tp, "fn": fn, "tn": tn, "fp": fp}
    out["sensitivity"] = tp / (tp + fn) if tp + fn else np.nan
    out["specificity"] = tn / (tn + fp) if tn + fp else np.nan
    out["ppv"] = tp / (tp + fp) if tp + fp else np.nan
    out["npv"] = tn / (tn + fn) if tn + fn else np.nan
    baccs = []
    for m in (male, ~male):
        if m.sum() and len(np.unique(y[m])) > 1:
            t, f_, n_, p_ = confusion(y[m], pred[m])
            baccs.append(((t / (t + f_)) + (n_ / (n_ + p_))) / 2)
        else:
            baccs.append(np.nan)
    out["bacc_sexmacro"] = np.nanmean(baccs)
    return out


# ── bootstrap ─────────────────────────────────────────────────────────────────

def strata_indices(y, male) -> list[np.ndarray]:
    """Resampling strata: class x sex, preserving composition across replicates."""
    groups = []
    for c in (0, 1):
        for s in (True, False):
            idx = np.where((y == c) & (male == s))[0]
            if len(idx):
                groups.append(idx)
    return groups


def bootstrap_metrics(y, preds: dict, male, n_boot, rng, keys):
    """Bootstrap all tests on the SAME resamples, so differences stay paired."""
    groups = strata_indices(y, male)
    acc = {name: {k: np.empty(n_boot) for k in keys} for name in preds}
    for b in range(n_boot):
        take = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        yb, mb = y[take], male[take]
        for name, pred in preds.items():
            m = metric_set(yb, pred[take], mb)
            for k in keys:
                acc[name][k][b] = m[k]
    return acc


def ci_from_draws(v, alpha=0.05):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if not len(v):
        return (np.nan, np.nan)
    return (float(np.percentile(v, 100 * alpha / 2)),
            float(np.percentile(v, 100 * (1 - alpha / 2))))


# ── DeLong (Sun & Xu 2014 fast algorithm) for two correlated AUCs ─────────────

def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _fast_delong(preds_sorted, m):
    """preds_sorted: (k, n) array, positives in the FIRST m columns. Returns
    (aucs, covariance matrix)."""
    k, n = preds_sorted.shape
    nn = n - m
    tx = np.empty([k, m]); ty = np.empty([k, nn]); tz = np.empty([k, n])
    for r in range(k):
        tx[r] = _midrank(preds_sorted[r, :m])
        ty[r] = _midrank(preds_sorted[r, m:])
        tz[r] = _midrank(preds_sorted[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / nn - float(m + 1.0) / 2.0 / nn
    v01 = (tz[:, :m] - tx) / nn
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    sx = np.atleast_2d(sx); sy = np.atleast_2d(sy)
    return aucs, sx / m + sy / nn


def delong_test(y, score_a, score_b):
    """Two-sided DeLong test comparing correlated AUCs of score_a and score_b.
    Scores must be oriented so HIGHER = more likely positive."""
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return dict(auc_a=np.nan, auc_b=np.nan, diff=np.nan,
                    ci_low=np.nan, ci_high=np.nan, p=np.nan)
    order = np.argsort(-y, kind="mergesort")  # positives first
    m = int((y == 1).sum())
    preds = np.vstack([np.asarray(score_a, float)[order],
                       np.asarray(score_b, float)[order]])
    aucs, cov = _fast_delong(preds, m)
    var_diff = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = aucs[0] - aucs[1]
    if var_diff <= 0:
        return dict(auc_a=aucs[0], auc_b=aucs[1], diff=diff,
                    ci_low=np.nan, ci_high=np.nan, p=np.nan)
    se = np.sqrt(var_diff)
    z = diff / se
    zc = stats.norm.ppf(0.975)
    return dict(auc_a=float(aucs[0]), auc_b=float(aucs[1]), diff=float(diff),
                ci_low=float(diff - zc * se), ci_high=float(diff + zc * se),
                p=float(2 * (1 - stats.norm.cdf(abs(z)))))


# ── paired analysis ───────────────────────────────────────────────────────────

def mcnemar_exact(pred_a, pred_b, correct_when):
    """Exact McNemar on discordant pairs.

    `correct_when` is the prediction value that counts as CORRECT in this stratum
    (1 among SAA+, i.e. sensitivity; 0 among SAA-, i.e. specificity).
    b = A correct & B wrong, c = A wrong & B correct.
    """
    a_ok = pred_a == correct_when
    b_ok = pred_b == correct_when
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    n = b + c
    p = 1.0 if n == 0 else float(stats.binomtest(b, n, 0.5).pvalue)
    return dict(discordant_a_only=b, discordant_b_only=c, n_discordant=n, p_mcnemar=p)


def paired_difference(y, pred_a, pred_b, male, stratum, n_boot, rng):
    """Bootstrap the paired difference (A = panel minus B = 40-item) within one stratum.

    stratum='pos' -> sensitivity among SAA+;  'neg' -> specificity among SAA-.
    """
    sel = (y == 1) if stratum == "pos" else (y == 0)
    correct_when = 1 if stratum == "pos" else 0
    ys, a, b_, ms = y[sel], pred_a[sel], pred_b[sel], male[sel]
    if sel.sum() == 0:
        return None
    prop_a = float((a == correct_when).mean())
    prop_b = float((b_ == correct_when).mean())

    # resample within sex to preserve composition; class is fixed by the stratum
    groups = [np.where(ms == s)[0] for s in (True, False)]
    groups = [g for g in groups if len(g)]
    draws = np.empty(n_boot)
    for i in range(n_boot):
        take = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        draws[i] = ((a[take] == correct_when).mean()
                    - (b_[take] == correct_when).mean())
    lo, hi = ci_from_draws(draws)
    mc = mcnemar_exact(a, b_, correct_when)
    return dict(
        n=int(sel.sum()),
        prop_panel=prop_a, prop_full=prop_b,
        diff_panel_minus_full=prop_a - prop_b,
        diff_ci_low=lo, diff_ci_high=hi,
        loss_full_minus_panel=prop_b - prop_a,
        loss_ci_low=-hi, loss_ci_high=-lo,
        **mc,
    )


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-items", type=int, default=9,
                    help="which panel size from summary_saa_c3.csv to analyse")
    ap.add_argument("--complete-only", action="store_true",
                    help="sensitivity analysis: drop evaluation participants with any "
                         "imputed (missing) UPSIT item; Discovery is not reported")
    args = ap.parse_args()

    summary = RESULTS / "summary_saa_c3.csv"
    summ = pd.read_csv(summary)
    row = summ[summ["n_items"] == args.n_items]
    if row.empty:
        raise SystemExit(f"no {args.n_items}-item panel in {summary}")
    row = row.iloc[0]
    items = str(row["items"]).split()
    cut_m, cut_f = float(row["cutoff_male"]), float(row["cutoff_female"])
    panel_name = f"panel_{args.n_items}item"
    print(f"panel ({args.n_items} items): {' '.join(items)}")
    if "scents" in row:
        print(f"  scents: {row['scents']}")
    print(f"  cutoffs: male <= {cut_m:g}, female <= {cut_f:g}")
    print(f"comparator: 40-item UPSIT at or below the 15th percentile   bootstrap replicates: {N_BOOT}\n")

    keys = ["sensitivity", "specificity", "bacc_sexmacro", "ppv", "npv"]
    boot_keys = ["bacc_sexmacro", "ppv", "npv"]      # sensitivity and specificity: Wilson
    cohorts = {c: v for c, v in COHORTS.items() if not (args.complete_only and v[1])}
    ci_rows, paired_rows = [], []

    for cohort, (key, optimistic) in cohorts.items():
        df = load_data(key)
        if args.complete_only:
            df = df[pd.to_numeric(df["n_missing_items"], errors="coerce").fillna(0) == 0]
        y = pd.to_numeric(df[TARGET], errors="coerce").astype(int).to_numpy()
        tests, male = build_tests(df, items, cut_m, cut_f)
        preds = {k: v[0] for k, v in tests.items()}
        scores = {k: v[1] for k, v in tests.items()}

        rng = np.random.default_rng(SEED)
        draws = bootstrap_metrics(y, preds, male, N_BOOT, rng, boot_keys)

        for name, pred in preds.items():
            m = metric_set(y, pred, male)
            for metric in keys:
                if metric == "sensitivity":
                    _, lo, hi = wilson(m["tp"], m["tp"] + m["fn"])
                elif metric == "specificity":
                    _, lo, hi = wilson(m["tn"], m["tn"] + m["fp"])
                else:
                    lo, hi = ci_from_draws(draws[name][metric])
                ci_rows.append(dict(cohort=cohort, optimistic=optimistic, test=name,
                                    metric=metric, n=m["n"], n_pos=m["n_pos"], n_neg=m["n_neg"],
                                    estimate=m[metric], ci_low=lo, ci_high=hi,
                                    ci_method="wilson" if metric in ("sensitivity", "specificity")
                                    else "bootstrap"))

        if optimistic:      # the paired comparisons are reported for the evaluation cohorts
            continue
        # paired panel-vs-40
        rng = np.random.default_rng(SEED + 1)
        for stratum, label in [("pos", "sensitivity"), ("neg", "specificity")]:
            res = paired_difference(y, preds[panel_name], preds["full_upsit_40item"],
                                    male, stratum, N_BOOT, rng)
            if res:
                paired_rows.append(dict(cohort=cohort, metric=label, **res))
        # DeLong on raw scores (ranking ability, cutoff-free)
        dl = delong_test(y, scores[panel_name], scores["full_upsit_40item"])
        paired_rows.append(dict(cohort=cohort, metric="auc",
                                n=int(len(y)), prop_panel=dl["auc_a"],
                                prop_full=dl["auc_b"],
                                diff_panel_minus_full=dl["diff"],
                                diff_ci_low=dl["ci_low"], diff_ci_high=dl["ci_high"],
                                loss_full_minus_panel=-dl["diff"] if dl["diff"] == dl["diff"] else np.nan,
                                loss_ci_low=-dl["ci_high"], loss_ci_high=-dl["ci_low"],
                                p_mcnemar=np.nan, p_delong=dl["p"],
                                n_discordant=np.nan, discordant_a_only=np.nan,
                                discordant_b_only=np.nan))

    ci = pd.DataFrame(ci_rows)
    pr = pd.DataFrame(paired_rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f"{args.n_items}item" + ("_complete" if args.complete_only else "")
    ci_path = RESULTS / f"inference_ci_{tag}.csv"
    pr_path = RESULTS / f"paired_{tag}.csv"
    ci.to_csv(ci_path, index=False)
    pr.to_csv(pr_path, index=False)

    # ── printed report ────────────────────────────────────────────────────────
    def fmt(e, lo, hi):
        if e != e:
            return "—"
        return f"{e:.3f} ({lo:.3f}–{hi:.3f})"

    print("=" * 92)
    print("TABLE: metrics with 95% CIs   [* = optimistic, panel developed here]")
    print("=" * 92)
    for cohort, (_k, opt) in cohorts.items():
        c = ci[ci.cohort == cohort]
        star = " *" if opt else ""
        n = int(c["n"].iloc[0]); npos = int(c["n_pos"].iloc[0]); nneg = int(c["n_neg"].iloc[0])
        print(f"\n{cohort}{star}  n={n} ({npos} SAA+ / {nneg} SAA-)")
        print(f"  {'test':20s} {'sensitivity':>22s} {'specificity':>22s} {'bal. accuracy':>22s}")
        for t in [panel_name, "full_upsit_40item"]:
            s = c[(c.test == t) & (c.metric == "sensitivity")].iloc[0]
            p = c[(c.test == t) & (c.metric == "specificity")].iloc[0]
            b = c[(c.test == t) & (c.metric == "bacc_sexmacro")].iloc[0]
            print(f"  {t:20s} "
                  f"{fmt(s.estimate, s.ci_low, s.ci_high):>22s} "
                  f"{fmt(p.estimate, p.ci_low, p.ci_high):>22s} "
                  f"{fmt(b.estimate, b.ci_low, b.ci_high):>22s}")
        print("    (sens/spec intervals Wilson; balanced accuracy bootstrap)")

    print("\n" + "=" * 92)
    print(f"TABLE: PAIRED {args.n_items}-item vs 40-item")
    print("=" * 92)
    for cohort in pr.cohort.unique():
        p = pr[pr.cohort == cohort]
        print(f"\n{cohort}")
        for _, r in p.iterrows():
            if r.metric == "auc":
                print(f"  AUC          panel {r.prop_panel:.3f}  40-item {r.prop_full:.3f}  "
                      f"diff {r.diff_panel_minus_full:+.3f} "
                      f"({r.diff_ci_low:+.3f}–{r.diff_ci_high:+.3f})  "
                      f"DeLong p={r.p_delong:.3g}")
            else:
                print(f"  {r.metric:12s} panel {r.prop_panel:.3f}  40-item {r.prop_full:.3f}  "
                      f"loss {r.loss_full_minus_panel:+.3f} "
                      f"({r.loss_ci_low:+.3f}–{r.loss_ci_high:+.3f})  "
                      f"McNemar p={r.p_mcnemar:.3g}")
                print(f"               discordant: panel-only-correct "
                      f"{int(r.discordant_a_only)}, 40-only-correct "
                      f"{int(r.discordant_b_only)} (n={int(r.n_discordant)})")

    print(f"\nwrote {ci_path}")
    print(f"wrote {pr_path}")
    print("\nNOTE PPV/NPV are at each cohort's own SAA prevalence, not a screening prevalence.")


if __name__ == "__main__":
    main()
