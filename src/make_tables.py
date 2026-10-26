"""Write the paper's tables and supplementary tables as CSV files.

Every number is rounded once, from full precision. Point estimates are recomputed here
from the analysis datasets and checked against the pipeline's own result files;
confidence intervals and paired tests are read from those files.

    python make_tables.py      (run_all.sh step 7, run from src/)

Inputs, all under OUTPUT_DIR (see paths.py):
    data/          analysis datasets and the Discovery/Validation split registry
    cohort/        cohort list and the Table 1 source table
    checkpoint/    prepared PPMI table (participant flow, Figure 1)
    results/       genetic algorithm, inference and sensitivity analyses
    crosscultural/ internationally portable test

Writes tables/: Table 1 (full and core layouts), Tables 2, 2b, 3 and 3b, the Figure 1
and Figure 3 numbers, Supplementary Tables S1-S14 (numbered in the order the paper's
text cites them; S3 and S9 each have a continuation table), and INDEX.csv, which lists every file with its table number and title.
"""
from __future__ import annotations

import csv
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import define_cohorts as dc  # noqa: E402
from odour_names import NAMES  # noqa: E402
import paths  # noqa: E402

RES = paths.RESULTS
DATA = paths.DATA
CC = paths.CROSSCULTURAL
OUT = paths.TABLES
Y, SEX = "SAA_SAA-Status-bin", "DEMO_SEX"
ARMS = {"Discovery": "c3_develop_train", "Validation": "c3_develop_test", "iRBD": "c2_irbd_eval", "PD": "c1_pd_eval"}
CI_COHORT = {"Discovery": "C3_discovery", "Validation": "C3_validation", "iRBD": "C2_iRBD", "PD": "C1_PD"}
EVAL = ["Validation", "iRBD", "PD"]
SHORT = (9, 13)             # the 9-odour test and the longer 13-odour test
MINUS = "−"


# ── formatting: exactly one rounding step ────────────────────────────────────
def f(x, p=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    s = str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-p), rounding=ROUND_HALF_UP))
    s = "0" if s in ("-0", "0") and p == 0 else s
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s.replace("-", MINUS)


def pval(p):
    return "<0.001" if p < 0.001 else (f(p, 3) if p < 0.1 else f(p, 2))


def ci(est, lo, hi, p=2, sep="–"):
    return f"{f(est, p)} ({f(lo, p)}{sep}{f(hi, p)})"


def odours(items):
    return ", ".join(NAMES[int(i)] for i in items)


# ── data and metrics ─────────────────────────────────────────────────────────
arms = {k: pd.read_csv(DATA / f"upsit_c123r_{v}.csv", low_memory=False) for k, v in ARMS.items()}


def metrics(d, pred, score):
    y = d[Y].astype(int).to_numpy()
    male = (d[SEX] == 1).to_numpy()
    ba = np.mean([(pred[g & (y == 1)].mean() + 1 - pred[g & (y == 0)].mean()) / 2 for g in (male, ~male)])
    return dict(BA=ba, Se=pred[y == 1].mean(), Sp=1 - pred[y == 0].mean(),
                PPV=pred[y == 1].sum() / pred.sum(), NPV=(1 - pred[y == 0]).sum() / (1 - pred).sum(),
                AUC=roc_auc_score(y, score), TP=int(pred[y == 1].sum()), FN=int((1 - pred[y == 1]).sum()),
                TN=int((1 - pred[y == 0]).sum()), FP=int(pred[y == 0].sum()), n=len(y), npos=int(y.sum()))


def panel_metrics(items, cm, cf, cohort):
    d = arms[cohort]
    sc = d[[f"UPSIT_SCENT-{int(i):02d}-CORRECT" for i in items]].sum(1).to_numpy()
    male = (d[SEX] == 1).to_numpy()
    return metrics(d, np.where(male, sc <= cm, sc <= cf).astype(int), -sc)


def full_metrics(cohort, rule="percentile", cuts=None):
    """40-item test: PPMI's percentile rule, or `cuts` (male, female) on the total score."""
    d = arms[cohort]
    tot = d["UPSIT_TOTAL-CORRECT"].to_numpy()
    male = (d[SEX] == 1).to_numpy()
    pred = ((d["upsit_percentile"] <= 15).to_numpy() if rule == "percentile"
            else np.where(male, tot <= cuts[0], tot <= cuts[1])).astype(int)
    return metrics(d, pred, -tot)


summary = pd.read_csv(RES / "summary_saa_c3.csv", dtype={"items": str})
PANELS = {int(r.n_items): (str(r["items"]).split(), int(r.cutoff_male), int(r.cutoff_female), int(r.n_seeds))
          for _, r in summary.iterrows()}
# The 40-item cut-offs fitted on Discovery (evaluate_comparators.py; one pair for every row).
base = pd.read_csv(paths.COMPARATORS)
_fc = base.loc[base.model_name.eq("full_upsit"), ["cutoff_male", "cutoff_female"]].drop_duplicates()
assert len(_fc) == 1, _fc
FULL_CUT = (int(_fc.iloc[0].cutoff_male), int(_fc.iloc[0].cutoff_female))
EST = {(c, k): panel_metrics(PANELS[k][0], PANELS[k][1], PANELS[k][2], c) for c in ARMS for k in PANELS}
for c in ARMS:
    EST[(c, 40)] = full_metrics(c)
    EST[(c, "40fit")] = full_metrics(c, "fitted", FULL_CUT)
for k in PANELS:      # the recomputation must reproduce the pipeline exactly
    r = summary[summary.n_items == k].iloc[0]
    for c, col in [("Discovery", "train_bacc_macro"), ("Validation", "c3_test_bacc_macro"),
                   ("iRBD", "c2_irbd_bacc_macro"), ("PD", "c1_pd_bacc_macro")]:
        assert abs(EST[(c, k)]["BA"] - r[col]) < 1e-9, (k, c)
CIF = {k: pd.read_csv(RES / f"inference_ci_{k}item.csv") for k in SHORT}
PAIRED = {k: pd.read_csv(RES / f"paired_{k}item.csv").set_index(["cohort", "metric"]) for k in SHORT}


def ci_row(table, cohort, test, metric):
    return table[(table.cohort == CI_COHORT[cohort]) & (table.test == test) & (table.metric == metric)].iloc[0]


for k in SHORT:
    for c in ARMS:
        for test, key in [(f"panel_{k}item", k), ("full_upsit_40item", 40)]:
            for metric, m in [("sensitivity", "Se"), ("specificity", "Sp"), ("bacc_sexmacro", "BA"), ("ppv", "PPV"), ("npv", "NPV")]:
                assert abs(ci_row(CIF[k], c, test, metric).estimate - EST[(c, key)][m]) < 1e-9, (k, c, test, metric)
    for c in EVAL:
        a = PAIRED[k].loc[(CI_COHORT[c], "auc")]
        assert abs(a.prop_panel - EST[(c, k)]["AUC"]) < 1e-9 and abs(a.prop_full - EST[(c, 40)]["AUC"]) < 1e-9


# ── output ───────────────────────────────────────────────────────────────────
INDEX: list[tuple[str, str, str]] = []


def emit(name, header, rows, table=None, title=None):
    """Write one table as tables/<name>.csv and list it in INDEX.csv."""
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    INDEX.append((table, title, f"{name}.csv"))


# Numbers the paper quotes from the table notes: printed at the end, not written to any CSV.
NOTES: list[str] = []


def lengths_text(ks, conj="or"):
    """[11, 12, 18, 19, 20] -> '11, 12 or 18–20'."""
    runs = []
    for k in sorted(int(k) for k in ks):
        if runs and k == runs[-1][-1] + 1:
            runs[-1].append(k)
        else:
            runs.append([k])
    parts = [f"{r[0]}–{r[-1]}" if len(r) > 2 else ", ".join(map(str, r)) for r in runs]
    return ", ".join(parts[:-1]) + f" {conj} " + parts[-1] if len(parts) > 1 else (parts[0] if parts else "none")


SHOWN = {"BA": "Bal Acc", "Se": "Sens", "Sp": "Spec"}      # metric names as printed in the tables
H2 = ["Odours (n)", "Cut-off ≤ male", "Cut-off ≤ female", "Discovery Bal Acc"] + [f"{c} {SHOWN[m]}" for c in EVAL for m in ("BA", "Se", "Sp")]


def perf_row(label, cm, cf, key):
    return [label, str(cm), str(cf), f(EST[("Discovery", key)]["BA"])] + [f(EST[(c, key)][m]) for c in EVAL for m in ("BA", "Se", "Sp")]


# ════════════════════════════════════════════════════════════════════════════
# MAIN TABLES
# ════════════════════════════════════════════════════════════════════════════
# ── Table 1 ──────────────────────────────────────────────────────────────────
RACES = ["White", "Black", "Asian", "American Indian / Alaska Native", "Other", "Unknown", "More than one race"]
# Race categories are mutually exclusive (more than one ticked -> "More than one race");
# ethnicity is one question with three answers; the three ancestry questions are separate
# yes/no/unknown items and need not sum to n. "≤15th percentile" is PPMI's own percentile
# variable (Brumm norms). Age is age at the baseline visit.
demo = pd.read_csv(paths.COHORT / "demographics_by_cohort_revised.csv", index_col=0)
T1 = [("**Age**", None), ("Mean (SD)", "Age, mean (SD)"), ("Median (IQR)", "Age, median [IQR]"), ("Range", "Age, range"),
      ("Age at PD diagnosis, mean (SD)", "Age at PD diagnosis, mean (SD)"),
      ("**Sex**", None), ("Female, n (%)", "Female, n (%)"), ("Male, n (%)", "Male, n (%)"),
      ("**Race**", None)] + [(f"{r}, n (%)", f"Race: {r}, n (%)") for r in RACES] + [
      ("**Ethnicity**", None), ("Hispanic or Latino, n (%)", "Hispanic or Latino ethnicity, n (%)"),
      ("Not Hispanic or Latino, n (%)", "Not Hispanic or Latino, n (%)"),
      ("Unknown or declined, n (%)", "Ethnicity unknown or declined, n (%)"),
      ("**Ancestry (self-reported, optional)**", None)] + [
      (f"{r} descent, n (%)", f"Ancestry: {r} descent, n (%)") for r in
      ["Ashkenazi Jewish", "Basque", "African Berber"]] + [
      (f"{r}: unknown or declined, n (%)", f"Ancestry: {r} unknown or declined, n (%)") for r in
      ["Ashkenazi Jewish", "Basque", "African Berber"]] + [
      ("**Cognitive**", None), ("Education years, mean (SD)", "Education, years, mean (SD)"), ("MoCA total, mean (SD)", "MoCA total, mean (SD)"),
      ("**PD-associated features**", None), ("MDS-UPDRS III, mean (SD)", "MDS-UPDRS Part III, mean (SD)"),
      ("UPSIT score, mean (SD)", "UPSIT total, mean (SD)"), ("UPSIT score ≤15th percentile, n (%)", "UPSIT ≤15th percentile (hyposmic), n (%)"),
      ("UPSIT administered in clinic, n (%)", "UPSIT administered in clinic, n (%)"), ("RBDSQ, median (IQR)", "RBDSQ, median [IQR]"),
      ("αsyn-SAA positive, n (%)", "SAA positive, n (%)")]
n = demo.loc["n"]
# make_table1.py writes a race row only when it is not empty: every such row must be shown here.
extra = [i for i in demo.index if str(i).startswith("Race: ") and str(i)[6:].removesuffix(", n (%)") not in RACES]
assert not extra, f"race categories missing from Table 1: {extra}"
hdr = ["Characteristic", f"Hyposmia-enriched controls (n={int(n['C3 controls']):,})", f"iRBD (n={int(n['C2 iRBD']):,})", f"PD (n={int(n['C1 PD']):,})"]
rows = []
for lab, key in T1:
    if key is None:
        rows.append([lab.strip("*"), "", "", ""])
        continue
    vals = [re.sub(r"^(\d{4,})", lambda m: f"{int(m.group(1)):,}", str(demo.loc[key, c]).replace("[", "(").replace("]", ")"))
            for c in ["C3 controls", "C2 iRBD", "C1 PD"]]
    rows.append([lab] + vals)
emit("Table1_baseline_characteristics", hdr, rows, "Table 1", "Baseline characteristics")

# The same table without the optional ethnicity and ancestry rows.
_OPTIONAL = {"Not Hispanic or Latino, n (%)", "Ethnicity unknown or declined, n (%)"} | {
    f"Ancestry: {r} descent, n (%)" for r in ["Ashkenazi Jewish", "Basque", "African Berber"]} | {
    f"Ancestry: {r} unknown or declined, n (%)" for r in ["Ashkenazi Jewish", "Basque", "African Berber"]}
_core_t1 = [(lab, key) for lab, key in T1
            if key not in _OPTIONAL and lab != "**Ancestry (self-reported, optional)**"]
assert len(T1) - len(_core_t1) == 9, len(_core_t1)   # 8 optional rows + the block heading
_core_rows = [r for (lab, _k), r in zip(T1, rows) if (lab, _k) in _core_t1]
assert len(_core_rows) == len(_core_t1)
emit("Table1_baseline_characteristics_core", hdr, _core_rows, "Table 1 (core)",
     "Baseline characteristics without the optional ethnicity and ancestry rows")

# ── Table 2 and 2b ───────────────────────────────────────────────────────────
# The best test the genetic algorithm found at each length, selected on Discovery.
rows = [perf_row(str(k), PANELS[k][1], PANELS[k][2], k) for k in sorted(PANELS)]
emit("Table2_length_vs_performance", H2, rows, "Table 2", "Test length vs performance")
# Note: the wider local search (Supplementary Table S9) against the genetic algorithm, and the cohort sizes.
ls = pd.read_csv(RES / "local_search.csv")
same = ls[ls.same_as_ga].n_items
ga_better = ls[ls.on_ga_front & (ls.gain_over_ga < -1e-12)].n_items
ties = ls[ls.on_ga_front & ~ls.same_as_ga & (ls.gain_over_ga.abs() <= 1e-12)].n_items
gain = ls.discovery_bacc.max() - summary.train_bacc_macro.max()      # best local-search vs best genetic-algorithm test
bd = ci_row(CIF[9], "Discovery", "panel_9item", "sensitivity")       # the balanced Discovery subset
sizes = ", ".join([f"Discovery (balanced) {int(bd.n_pos)} / {int(bd.n_neg)}"] +
                  [f"{c} {EST[(c, 9)]['npos']} / {EST[(c, 9)]['n'] - EST[(c, 9)]['npos']}" for c in EVAL])
NOTES.append(f"Table 2: αsyn-SAA+ / − {sizes}; local search finds the genetic algorithm's test at {lengths_text(same)} odours, "
             f"nothing better at {lengths_text(ga_better)}, a different test with the same score at {lengths_text(ties)}; no "
             f"genetic-algorithm run returned {lengths_text(ls[~ls.on_ga_front].n_items, 'and')} odours; local-search tests up to "
             f"{f(100 * gain, 0)} point higher on Discovery")

rows = [[str(k), odours(PANELS[k][0]), str(PANELS[k][3])] for k in sorted(PANELS)]
emit("Table2b_panel_odours", ["Odours (n)", "Odours", "Genetic-algorithm seeds that found it (of 10)"], rows,
     "Table 2b", "Odours in each test")

# ── Table 3 and 3b ───────────────────────────────────────────────────────────
# Short tests use sex-specific cut-offs fitted on the balanced Discovery subset; the
# 40-item test uses PPMI's age- and sex-specific percentile (positive at or below 15).
rows = [perf_row(str(k), PANELS[k][1], PANELS[k][2], k) for k in SHORT]
rows.append(perf_row("40", "≤15th percentile*", "≤15th percentile*", 40))
emit("Table3_short_tests_vs_40item", H2, rows, "Table 3", "Short tests vs the 40-item UPSIT")
# Note: the 13-odour test is the shortest within 0.001 of the highest Discovery balanced accuracy.
top = summary.loc[summary.train_bacc_macro.idxmax()]
near = min(k for k in PANELS if EST[("Discovery", k)]["BA"] >= top.train_bacc_macro - 0.001)
NOTES.append(f"Table 3: shortest test within 0.001 of the highest Discovery Bal Acc: {near} odours "
             f"({f(EST[('Discovery', near)]['BA'], 3)}, against {f(top.train_bacc_macro, 3)} for {int(top.n_items)} odours)")

# Intervals (inference_ci_paired.py): Wilson score for Se and Sp; stratified bootstrap for BA, PPV and NPV.
rows = []
for c in ARMS:
    for k, test, label in [(9, "panel_9item", "9 odours"), (13, "panel_13item", "13 odours"), (9, "full_upsit_40item", "40 items")]:
        key = 40 if label == "40 items" else k
        cell = []
        for metric in ("bacc_sexmacro", "sensitivity", "specificity", "ppv", "npv"):
            r = ci_row(CIF[k], c, test, metric)
            cell.append(ci(r.estimate, r.ci_low, r.ci_high))
        rows.append([c + ("†" if c == "Discovery" else ""), label] + cell + [f(EST[(c, key)]["AUC"])])
emit("Table3b_estimates_95CI", ["Cohort", "Test", "Bal Acc", "Sens", "Spec", "PPV", "NPV", "AUC"], rows,
     "Table 3b", "Comparison with 95% CIs and paired tests")
rows = []
for c in EVAL:
    for k in SHORT:
        a, se, sp = (PAIRED[k].loc[(CI_COHORT[c], m)] for m in ("auc", "sensitivity", "specificity"))
        rows.append([c, f"{k} odours", ci(a.loss_full_minus_panel, a.loss_ci_low, a.loss_ci_high, 3, " to "), pval(a.p_delong),
                     ci(se.diff_panel_minus_full, se.diff_ci_low, se.diff_ci_high, 3, " to "), pval(se.p_mcnemar),
                     ci(sp.diff_panel_minus_full, sp.diff_ci_low, sp.diff_ci_high, 3, " to "), pval(sp.p_mcnemar)])
emit("Table3b_paired_differences", ["Cohort", "Test", "AUC loss (95% CI)", "DeLong p", "Sens difference (95% CI)", "McNemar p (Sens)",
                                    "Spec difference (95% CI)", "McNemar p (Spec)"], rows,
     "Table 3b (continued)", "Paired differences vs the 40-item UPSIT")
# Note: in iRBD the 9-odour and 40-item tests call every αsyn-SAA-negative participant the same way.
d = arms["iRBD"]
sc = d[[f"UPSIT_SCENT-{int(i):02d}-CORRECT" for i in PANELS[9][0]]].sum(1).to_numpy()
p9 = np.where((d[SEX] == 1).to_numpy(), sc <= PANELS[9][1], sc <= PANELS[9][2])
neg = (d[Y].astype(int) == 0).to_numpy()
agree = int((p9 == (d.upsit_percentile <= 15).to_numpy())[neg].sum())
NOTES.append(f"Table 3b: in iRBD the 9-odour and 40-item tests classify {agree} of {int(neg.sum())} αsyn-SAA-negative participants identically")

# ── Figure 1: participant flow ───────────────────────────────────────────────
P, _ = dc.build_participant_level(paths.CHECKPOINT)
cohort, funnel = dc.apply_inclusion(P)
fn = dict(funnel)
steps = [("PPMI participants (in-person study)", "dataset == PPMI", None),
         ("Definitive αsyn-SAA result (positive or negative)", "+ definitive SAA (Pos/Neg)", "without one"),
         ("Baseline UPSIT total available", "+ has UPSIT total", "without one"),
         ("Baseline UPSIT is the Revised form", "+ baseline UPSIT is the Revised form", "took the Original UPSIT"),
         ("Aged ≥50 at that UPSIT (hyposmia classifiable)", "+ hyposmia classifiable", "under 50"),
         ("Not enrolled via a genetic-risk pathway", "+ not genetic-risk enrolled", "")]
rows, prev = [], None
for lab, key, why in steps:
    rows.append([lab, f"{fn[key]:,}", "—" if prev is None else f"{prev - fn[key]:,} {why}".strip()])
    prev = fn[key]
assert fn["+ assignable cohort definition"] == fn["+ hyposmia classifiable"]
ref = pd.read_csv(paths.COHORT / "cohort_definition_revised.csv")
assert set(ref.PATNO) == set(cohort.index)
emit("Figure1_participant_flow", ["Step", "Remaining", "Excluded at this step"], rows, "Figure 1", "Participant flow")
# Note: the cohort boxes below the funnel (sizes, αsyn-SAA+ / −).
reg = pd.read_csv(DATA / "split_registry_c123r.csv")
assert reg.cohort.value_counts().to_dict() == ref.group.value_counts().to_dict()
BOX = {"Discovery": reg[(reg.cohort == "C3_CTRL") & (reg.split == "discovery")],
       "Validation": reg[(reg.cohort == "C3_CTRL") & (reg.split == "validation")],
       "iRBD": reg[reg.cohort == "C2_iRBD"], "PD": reg[reg.cohort == "C1_PD"]}
for c in EVAL:      # the registry agrees with the analysis datasets
    assert len(BOX[c]) == EST[(c, 9)]["n"] and int(BOX[c].saa_bin.sum()) == EST[(c, 9)]["npos"], c
ctrl = ref[ref.group == "C3_CTRL"]
assert len(ctrl) == len(BOX["Discovery"]) + len(BOX["Validation"])
NOTES.append(f"Figure 1: n (αsyn-SAA+ / −); hyposmia-enriched controls {len(ctrl):,}, of whom "
             f"{int((ctrl.cohort_definition == 'Healthy Control').sum())} enrolled as healthy controls; "
             + "; ".join(f"{c} {len(s):,} ({int(s.saa_bin.sum())} / {int(len(s) - s.saa_bin.sum())})" for c, s in BOX.items())
             + f"; balanced Discovery subset {int(bd.n)} ({int(bd.n_pos)} / {int(bd.n_neg)})")

# ── Figure 3: classification of each cohort (% of participants; one square = 1%) ──
rows = []
for c in EVAL:
    for key, lab in [(40, "40 items"), (9, "9 odours")]:
        e = EST[(c, key)]
        pct = lambda v: f"{f(100 * v / e['n'], 0)}% ({v})"
        head = f"{c} (n={e['n']}, {f(100 * e['npos'] / e['n'], 0)}% SAA+)" if key == 40 else c
        rows.append([head, lab, pct(e["TP"]), pct(e["FN"]), pct(e["TN"]), pct(e["FP"]), f"{f(100 * (e['TP'] + e['TN']) / e['n'], 0)}%"])
emit("Figure3_classification", ["Cohort", "Test", "SAA+ called positive", "SAA+ missed", "SAA− called negative", "SAA− called positive",
                                "Correctly classified"], rows, "Figure 3", "Classification of each cohort (% of participants)")
pdn = EST[("PD", 9)]      # PD participants with a negative 9-odour test who are αsyn-SAA positive
NOTES.append(f"Figure 3: of PD participants with a negative 9-odour test, {pdn['FN']} of {pdn['FN'] + pdn['TN']} "
             f"({f(100 * pdn['FN'] / (pdn['FN'] + pdn['TN']), 0)}%) are αsyn-SAA positive")

# ════════════════════════════════════════════════════════════════════════════
# SUPPLEMENT: internationally portable test (S10-S14)
# ════════════════════════════════════════════════════════════════════════════
# Odours excluded as culturally specific, fixed before the constrained selection was run.
EXCLUDED = [
    ("02", "North-American confectionery flavour"),
    ("13", "North-American confectionery flavour; regional familiarity varies widely"),
    ("20", "Wintergreen is largely a North-American flavouring"),
    ("22", "North-American confectionery flavour"),
    ("25", "North-American food preparation"),
    ("35", "Artificial grape is a North-American confectionery flavour"),
]
rows = [(i, NAMES[int(i)], why, "In the 9-odour test" if i in PANELS[9][0] else "—") for i, why in EXCLUDED]
emit("S10_cross_cultural_excluded_odours", ["UPSIT item", "Odour", "Reason for exclusion", "Note"], rows,
     "Supplementary Table S10", "Odours excluded from the internationally portable test")

b = pd.read_csv(CC / "constrained_best_per_length.csv", dtype={"items": str})
rows = [[int(r.n_items), f"{int(r.cutoff_male)} / {int(r.cutoff_female)}", f(r.train_bacc_macro), str(int(r.n_seeds)), r.scents]
        for r in b.itertuples()]
emit("S11_cross_cultural_tests_by_length", ["Odours (n)", "Cut-off ≤ male / female", "Discovery Bal Acc",
                                           "Genetic-algorithm seeds that found it (of 10)", "Odours"], rows,
     "Supplementary Table S11", "Best internationally portable test at each length")

e = pd.read_csv(CC / "constrained_evaluation.csv")
rows = [[r.cohort + ("†" if r.cohort == "Discovery" else ""), int(r.n), ci(r.BA, r.BA_lo, r.BA_hi), ci(r.Se, r.Se_lo, r.Se_hi),
         ci(r.Sp, r.Sp_lo, r.Sp_hi), ci(r.PPV, r.PPV_lo, r.PPV_hi), ci(r.NPV, r.NPV_lo, r.NPV_hi), f(r.AUC), f(r.main_BA), f(r.main_AUC)]
        for r in e.itertuples()]
emit("S12_cross_cultural_performance",
     ["Cohort", "n", "Bal Acc", "Sens", "Spec", "PPV", "NPV", "AUC", "9-odour test Bal Acc", "9-odour test AUC"], rows,
     "Supplementary Table S12",
     f"Internationally portable 9-odour test ({odours(b[b.n_items == 9].iloc[0]['items'].split())})")

rows = [[r.cohort + ("†" if r.cohort == "Discovery" else ""), ci(r.dAUC_vs_main, r.dAUC_lo, r.dAUC_hi, 3, " to "), pval(r.dAUC_p)]
        for r in e.itertuples()]
emit("S13_cross_cultural_paired_tests", ["Cohort", "AUC difference, portable − 9-odour test (95% CI)", "DeLong p"], rows,
     "Supplementary Table S13", "Portable vs 9-odour test, same participants (main analysis)")

st = pd.read_csv(CC / "stability.csv")
pv = {k: st.pivot(index="split", columns="arm", values=k) for k in ("disc", "val", "val_auc", "irbd_bacc", "irbd_auc", "pd_bacc", "pd_auc")}
q = lambda s, p=3: f"{f(s.median(), p)} ({f(s.quantile(.25), p)} to {f(s.quantile(.75), p)})"
rows = []
for lab, k in (("Discovery Bal Acc", "disc"), ("Validation Bal Acc", "val"), ("Validation AUC", "val_auc"),
               ("iRBD Bal Acc", "irbd_bacc"), ("iRBD AUC", "irbd_auc"), ("PD Bal Acc", "pd_bacc"), ("PD AUC", "pd_auc")):
    t = pv[k]
    dlt = t["culture-constrained"] - t["unconstrained"]     # portable minus the test chosen from all 40 odours
    rows.append([lab, q(t["unconstrained"]), q(t["culture-constrained"]), q(dlt, 4), f"{int((dlt > 1e-12).sum())} / 30"])
emit("S14_cross_cultural_stability",
     ["Measure", "All 40 odours, median (IQR)", "Portable (34 odours), median (IQR)",
      "Paired difference, portable − all 40 odours, median (IQR)", "Re-splits favouring the portable test"], rows,
     "Supplementary Table S14",
     "Portable 9-odour test vs 9-odour test from all 40 odours, across 30 re-splits of the control cohort")
# Note: re-splits in which the portable test's iRBD AUC advantage reaches the main-split one (S13),
# at full precision, the same threshold crosscultural/03_stability.py counts against.
iadv = pv["irbd_auc"]["culture-constrained"] - pv["irbd_auc"]["unconstrained"]
main_adv = e.set_index("cohort").loc["iRBD", "dAUC_vs_main"]
NOTES.append(f"S14: iRBD AUC advantage of the portable test (main split {'+' if main_adv >= 0 else ''}{f(main_adv, 3)}) reached in "
             f"{int((iadv >= main_adv).sum())} of {len(iadv)} re-splits")

# ════════════════════════════════════════════════════════════════════════════
# SUPPLEMENT: robustness and sensitivity analyses (S1-S8)
# ════════════════════════════════════════════════════════════════════════════
cv = pd.read_csv(RES / "repeated_splits_curve.csv").set_index("n_items")
ra = pd.read_csv(RES / "auc_loss_summary.csv").set_index(["arm", "n_items"])
keep = list(cv.index[cv.n_replicates >= 20])     # lengths returned by at least 20 runs, as in Figure 2
rows = []
for k in keep:
    r = cv.loc[k]
    rows.append([str(k), str(int(r.n_replicates)), f(r.train_median), f"{f(r.val_median)} ({f(r.val_q25)}–{f(r.val_q75)})",
                 f"{f(r['val_p2.5'])}–{f(r['val_p97.5'])}", f(r.c2_irbd_median), f(r.c1_pd_median)] +
                [f(ra.loc[(a, k)].loss_median, 3) for a in ("val", "C2_iRBD", "C1_PD")])
emit("S3_repeated_splits", ["Odours (n)", "Runs", "Discovery Bal Acc", "Validation Bal Acc, median (IQR)",
                            "Validation Bal Acc, 95% range", "iRBD Bal Acc", "PD Bal Acc",
                            "AUC loss: Validation", "AUC loss: iRBD", "AUC loss: PD"], rows,
     "Supplementary Table S3", "Test length vs performance across 30 re-splits (Figure 2 data)")
# Figure 2B: how often each odour is in the best test of 8-10 odours across the re-split runs.
od = pd.read_csv(RES / "repeated_splits_odorants.csv", dtype={"item": str})
n_best = int(cv.loc[[8, 9, 10], "n_replicates"].sum())
rows = [[r.item.zfill(2), r.scent.strip(), str(int(r.n_panels)), f(100 * r.n_panels / n_best, 0),
         "yes" if r.item.zfill(2) in PANELS[9][0] else "—"] for r in od.itertuples()]
emit("S3_repeated_splits_odour_frequency",
     ["UPSIT item", "Odour", f"Tests containing it (of {n_best})", "%", "In the 9-odour test"], rows,
     "Supplementary Table S3 (continued)", f"Odours in the {n_best} best tests of 8–10 odours (Figure 2B)")

lr = {r.task: r for r in base[base.model_name.eq("age_sex_lr") & base.split.eq("validation")].itertuples()}
lr_disc = base[base.model_name.eq("age_sex_lr") & base.split.eq("discovery")].iloc[0]
# Age-and-sex sensitivity and specificity are means of the male and female values; every
# other row reports them over all participants.
rows = [["9 odours", f"{PANELS[9][1]} / {PANELS[9][2]}"] + perf_row("", 0, 0, 9)[3:],
        ["13 odours", f"{PANELS[13][1]} / {PANELS[13][2]}"] + perf_row("", 0, 0, 13)[3:],
        ["40 items, ≤15th percentile", "normative"] + perf_row("", 0, 0, 40)[3:],
        ["40 items, cut-off fitted on Discovery", f"{FULL_CUT[0]} / {FULL_CUT[1]}"] + perf_row("", 0, 0, "40fit")[3:],
        ["Age and sex only (logistic regression)‡", "—", f(lr_disc.bacc_macro)] +
        [f(getattr(lr[t], m)) for t in ("c3_internal", "c2_irbd", "c1_pd") for m in ("bacc_macro", "sensitivity_macro", "specificity_macro")]]
emit("S4_other_comparators", ["Test", "Cut-off ≤ male / female", "Discovery Bal Acc"] +
     [f"{c} {SHOWN[m]}" for c in EVAL for m in ("BA", "Se", "Sp")], rows,
     "Supplementary Table S4", "Other comparators, including a 40-item test with a cut-off fitted on Discovery")
# S3 note: reference levels for Figure 2 (main split, Validation BA).
NOTES.append(f"S3: Validation Bal Acc reference levels: 40 items at the ≤15th percentile {f(EST[('Validation', 40)]['BA'])}; "
             f"age and sex {f(lr['c3_internal'].bacc_macro)}")
# S4 note: Validation Bal Acc, 9 odours vs the 40-item test with a cut-off fitted on Discovery.
NOTES.append(f"S4: Validation Bal Acc {f(EST[('Validation', 9)]['BA'], 3)} vs {f(EST[('Validation', '40fit')]['BA'], 3)}")

rows = []
for k in SHORT:
    cc = pd.read_csv(RES / f"inference_ci_{k}item_complete.csv")
    pc = pd.read_csv(RES / f"paired_{k}item_complete.csv").set_index(["cohort", "metric"])
    for c in EVAL:
        g = lambda test, m: ci_row(cc, c, test, m)
        a = pc.loc[(CI_COHORT[c], "auc")]
        a_all = PAIRED[k].loc[(CI_COHORT[c], "auc")]
        rows.append([c, f"{k} odours", str(int(g(f"panel_{k}item", "sensitivity").n))] +
                    [f(g(f"panel_{k}item", m).estimate) for m in ("sensitivity", "specificity", "bacc_sexmacro")] +
                    [f(g("full_upsit_40item", m).estimate) for m in ("sensitivity", "specificity", "bacc_sexmacro")] +
                    [ci(a.loss_full_minus_panel, a.loss_ci_low, a.loss_ci_high, 3, " to "), pval(a.p_delong),
                     f(a_all.loss_full_minus_panel, 3)])
emit("S1_complete_cases", ["Cohort", "Test", "n (complete)", "Short test Sens", "Short test Spec", "Short test Bal Acc",
                           "40 items Sens", "40 items Spec", "40 items Bal Acc", "AUC loss (95% CI)", "DeLong p",
                           "AUC loss, all participants"], rows,
     "Supplementary Table S1", "Complete cases only")
# S1 note: participants left out for having any imputed item.
cc9 = pd.read_csv(RES / "inference_ci_9item_complete.csv")
NOTES.append("S1: excluded with an imputed item: " + ", ".join(
    f"{c} {EST[(c, 9)]['n'] - int(ci_row(cc9, c, 'panel_9item', 'sensitivity').n)}" for c in EVAL))

nm = pd.read_csv(RES / "normosmic_auc.csv")
rows = []
for k in SHORT:
    for c, key in (("Validation", "C3_validation"), ("iRBD", "C2_iRBD"), ("PD", "C1_PD")):
        for stratum in ("normosmic", "hyposmic", "all"):
            r = nm[(nm.n_items == k) & (nm.cohort == key) & (nm.stratum == stratum)].iloc[0]
            rows.append([c, f"{k} odours", stratum, str(int(r.n)), f"{int(r.n_pos)} / {int(r.n - r.n_pos)}",
                         ci(r.auc_panel, r.auc_panel_lo, r.auc_panel_hi), ci(r.auc_full, r.auc_full_lo, r.auc_full_hi),
                         f(-r.panel_minus_full, 3), pval(r.p_delong)])
emit("S5_normosmic", ["Cohort", "Test", "Participants", "n", "αsyn-SAA+ / −", "Short test AUC (95% CI)",
                      "40 items AUC (95% CI)", "AUC loss", "DeLong p"], rows,
     "Supplementary Table S5", "Discrimination among normosmic and hyposmic participants")

mc = pd.read_csv(RES / "mode_check.csv")
rows = []
for k in SHORT:
    for r in mc[mc.n_items == k].itertuples():
        stratum = r.stratum
        if stratum == "all" and r.cohort in ("C1_PD", "C2_iRBD"):
            a = arms["PD" if r.cohort == "C1_PD" else "iRBD"]
            stratum = f"all ({f(100 * (a.upsit_mode == 'Clinical Site').mean(), 1)}% clinic)"
        rows.append([r.cohort.replace("C3_validation", "Validation").replace("C1_PD", "PD").replace("C2_iRBD", "iRBD"), f"{k} odours",
                     stratum, str(int(r.n)), f"{int(r.n_pos)} / {int(r.n_neg)}", f(r.panel_sens), f(r.panel_spec), f(r.panel_auc),
                     f(r.full_sens), f(r.full_spec), f(r.full_auc), f(r.auc_loss, 3), pval(r.auc_loss_p)])
emit("S6_clinic_vs_remote", ["Cohort", "Test", "Administration", "n", "αsyn-SAA+ / −", "Short test Sens", "Short test Spec",
                              "Short test AUC", "40 items Sens", "40 items Spec", "40 items AUC", "AUC loss", "DeLong p"], rows,
     "Supplementary Table S6", "Clinic vs remote administration of the UPSIT")
# S6 note: clinic-tested Validation participants not enrolled as healthy controls.
_v = mc[(mc.n_items == 9) & (mc.cohort == "C3_validation")].set_index("stratum").n
NOTES.append(f"S6: {int(_v['clinic'] - _v['enrolled as healthy controls (all clinic)'])} clinic-tested Validation "
             f"participants were not enrolled as healthy controls")

bt = pd.read_csv(RES / "c3_balancing_sensitivity.csv")
label = lambda r: ("40 items, cut-off fitted on Discovery" if r.model == "full_upsit"
                   else f"{int(r.n_items)} odour" + ("s" if r.n_items > 1 else ""))
rows = [[label(r), f"{int(r.cut_M_balanced)} / {int(r.cut_F_balanced)}", f"{int(r.cut_M_unbalanced)} / {int(r.cut_F_unbalanced)}",
         f(r.bacc_macro_bal), f(r.bacc_macro_unb)] for r in bt.itertuples()]
emit("S7_full_vs_balanced_discovery", ["Test", "Cut-offs, balanced Discovery (male / female)",
                                        "Cut-offs, full Discovery (male / female)", "Validation Bal Acc, balanced fit",
                                        "Validation Bal Acc, full fit"], rows,
     "Supplementary Table S7", "Cut-offs fitted on the full rather than the class-balanced Discovery cohort")
# S7 note: size of the full and the balanced Discovery cohort.
dn = reg.query("split == 'discovery'").saa_bin      # the full Discovery cohort (split registry, read with Figure 1)
NOTES.append(f"S7: full Discovery {len(dn)} ({int(dn.sum())} / {int(len(dn) - dn.sum())}), balanced {int(bd.n)}")

# Every rule is fitted on the balanced Discovery subset and applied unchanged elsewhere.
op = pd.read_csv(RES / "operating_point_results.csv")
RULES = {"ga": "Balanced-accuracy optimum (main analysis)", "sens": "Target Discovery sensitivity ≥0.85",
         "age": "Age-adjusted, balanced-accuracy optimum", "age_sens": "Age-adjusted, target sensitivity ≥0.85"}
rows = []
for k in SHORT:
    for rule, lab in RULES.items():
        for c, key in (("Discovery†", "C3_discovery"), ("Validation", "C3_validation"), ("iRBD", "C2_iRBD"), ("PD", "C1_PD")):
            r = op[(op.n_items == k) & (op.rule == rule) & (op.cohort == key)].iloc[0]
            thr = (f"{int(r.thr_male)} / {int(r.thr_female)}" if rule in ("ga", "sens")
                   else f"z ≤ {f(r.thr_male)} / {f(r.thr_female)}")
            rows.append([f"{k} odours", lab, thr, c, f(r.sens), f(r.spec), f(r.bacc_sexmacro)])
emit("S8_alternative_cutoff_rules", ["Test", "Cut-off rule", "Cut-off (male / female)", "Cohort", "Sens", "Spec", "Bal Acc"], rows,
     "Supplementary Table S8", "Alternative cut-off rules, including age-adjusted cut-offs")

bs = pd.read_csv(RES / "baseline_saa_sensitivity.csv")
rows = []
for r in bs.itertuples():
    rows.append([r.scenario, f"{int(r.panel_length)} odours", r.cohort, str(int(r.n)), f"{int(r.cutoff_male)} / {int(r.cutoff_female)}",
                 f(r.se), f(r.sp), f(r.bacc_sexmacro), f(r.auc), ci(r.auc_loss, r.auc_loss_ci_low, r.auc_loss_ci_high, 3, " to "),
                 pval(r.p_delong)])
emit("S2_strictly_baseline_saa", ["Scenario", "Test", "Cohort", "n", "Cut-offs (male / female)", "Sens", "Spec", "Bal Acc", "AUC",
                                   "AUC loss vs 40 items (95% CI)", "DeLong p"], rows,
     "Supplementary Table S2", "Strictly baseline and discordant baseline αsyn-SAA results")

# ════════════════════════════════════════════════════════════════════════════
# SUPPLEMENT: local search (S9)
# ════════════════════════════════════════════════════════════════════════════

rows = []      # ls (local_search.csv) is read with Table 2
for r in ls.itertuples():
    status = ("no genetic-algorithm test of this length" if not r.on_ga_front else "same test as the genetic algorithm" if r.same_as_ga
              else "genetic algorithm higher" if r.gain_over_ga < -1e-12
              else "equal, different test" if abs(r.gain_over_ga) <= 1e-12 else "local search higher")
    rows.append([str(r.n_items), status, f(r.ga_discovery_bacc, 3), f(r.discovery_bacc, 3), f"{r.cutoff_male} / {r.cutoff_female}",
                 f(r.Validation_bacc), f(r.iRBD_bacc), f(r.PD_bacc), r.odours])
emit("S9_local_search", ["Odours (n)", "Local search vs genetic algorithm (Discovery)", "Genetic algorithm: Discovery Bal Acc",
                          "Local search: Discovery Bal Acc", "Cut-off ≤ male / female", "Validation Bal Acc", "iRBD Bal Acc",
                          "PD Bal Acc", "Odours (local search)"], rows,
     "Supplementary Table S9", "Local search at each length from 1 to 20 odours")

# Every metric for the genetic algorithm's and the local search's test at each length
# (shown once where both found the same test).
rows = []
for r in ls.itertuples():
    k = int(r.n_items)
    tests = []
    if r.on_ga_front:
        tests.append(("Both (same test)" if r.same_as_ga else "Genetic algorithm", PANELS[k][0], PANELS[k][1], PANELS[k][2]))
    if not r.same_as_ga:
        tests.append(("Local search", str(r.items).split(), int(r.cutoff_male), int(r.cutoff_female)))
    for label, items, cm, cf in tests:
        for c in ARMS:
            m = panel_metrics(items, cm, cf, c)
            if label != "Genetic algorithm":      # must reproduce local_search.py exactly
                if c == "Discovery":
                    assert abs(m["BA"] - r.discovery_bacc) < 1e-9, (k, c)
                else:
                    assert abs(m["BA"] - getattr(r, f"{c}_bacc")) < 1e-9 and abs(m["AUC"] - getattr(r, f"{c}_auc")) < 1e-9, (k, c)
            rows.append([str(k), label, c + ("†" if c == "Discovery" else ""), str(m["n"]), f"{cm} / {cf}"] +
                        [f(m[x]) for x in ("BA", "Se", "Sp", "PPV", "NPV", "AUC")] + [f(EST[(c, 40)]["AUC"] - m["AUC"], 3)])
emit("S9_local_search_all_metrics", ["Odours (n)", "Test", "Cohort", "n", "Cut-off ≤ male / female", "Bal Acc", "Sens", "Spec",
                                      "PPV", "NPV", "AUC", "AUC loss vs 40 items"], rows,
     "Supplementary Table S9 (continued)",
     "All performance metrics, genetic algorithm vs local search, each length from 1 to 20 odours")

# ── index of every file ──────────────────────────────────────────────────────
def table_order(row):
    """Main tables and figures in the order written, then S1, S2, ... (a continuation after its table)."""
    m = re.match(r"(?:Supplementary Table )?S(\d+)", row[0])
    return (1, int(m.group(1)), "continued" in row[0]) if m else (0, 0, False)


with open(OUT / "INDEX.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["Table", "Title", "File"])
    w.writerows(sorted(INDEX, key=table_order))
print(f"wrote {len(INDEX)} tables and INDEX.csv to {OUT}")
print("funnel:", funnel)
print("\nNumbers quoted in the table notes")
print("\n".join(sorted(NOTES, key=lambda n: table_order((n.split(":")[0], "", "")))))
