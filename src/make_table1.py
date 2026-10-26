"""Table 1: baseline characteristics by cohort (C1 PD, C2 iRBD, C3 controls).

Definitions:
  * Race uses mutually exclusive categories. PPMI records race as seven independent
    yes/no items; participants who ticked more than one are grouped as "More than one
    race", so each race block sums to the cohort n (asserted).
  * Hispanic/Latino is reported as a separate ethnicity question, not a race row.
  * MoCA is the 0-30 total (MoCA_MCATOT). MOCA_SCORE / COMPUTE_MOCA-Score are a
    0-2 derived category, not the total.
  * UPSIT administration mode (clinic or remote) is included.
  * Age at PD diagnosis (COMPUTE_AGEDIAG) is cross-checked against the raw diagnosis
    date and birth date; the check is printed to the log.

All values at each participant's baseline (earliest visit with a value).
Percentages use the cohort n as denominator; the number of missing values per variable
and cohort is printed to the log.

Inputs:  cohort/<cohort-file> (make_cohort_list.py) and the checkpoint
Output:  cohort/<out>.csv, the source of Table 1

run_all.sh step 2:
    python make_table1.py --cohort-file cohort_definition_revised.csv --out demographics_by_cohort_revised.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import define_cohorts as dc  # noqa: E402
import paths  # noqa: E402

HERE = paths.COHORT          # cohort list in, Table 1 source tables out
CHECKPOINT = paths.CHECKPOINT
COHORTS = [("C1_PD", "C1 PD"), ("C2_iRBD", "C2 iRBD"), ("C3_CTRL", "C3 controls")]
RACE = [("DEMO_RAWHITE", "White"), ("DEMO_RABLACK", "Black"), ("DEMO_RAASIAN", "Asian"),
        ("DEMO_RAINDALS", "American Indian / Alaska Native"),
        ("DEMO_RAHAWOPI", "Native Hawaiian / Pacific Islander"),
        ("DEMO_RANOS", "Other"), ("DEMO_RAUNKNOWN", "Unknown")]
# Separate self-reported ancestry questions on the same PPMI form. Each is its own
# yes / no / "unknown or prefer not to answer" item (codes 1 / 0 / 2), so these rows
# are NOT part of the race block and do not sum to n. Descriptive only.
ANCESTRY = [("DEMO_ASHKJEW", "Ashkenazi Jewish"), ("DEMO_BASQUE", "Basque"),
            ("DEMO_AFICBERB", "African Berber")]
NUM = ["AGE_AGE-AT-VISIT", "SOCIO_EDUCYRS", "MoCA_MCATOT", "UPDRS-III_NP3TOT",
       "COMPUTE_AGEDIAG", "UPSIT_TOTAL-CORRECT"]
OTHER = ["DEMO_SEX", "DEMO_HISPLAT", "UPSIT_UPSIT-SOURCE",
         "DEMO_BIRTHDT", "PD-DIAG_PDDXDT"] + [c for c, _ in ANCESTRY]


def ms(x):
    v = pd.to_numeric(x, errors="coerce").dropna()
    return f"{v.mean():.1f} ({v.std():.1f})" if len(v) else "—"


def med(x):
    v = pd.to_numeric(x, errors="coerce").dropna()
    return f"{v.median():.0f} [{v.quantile(.25):.0f}–{v.quantile(.75):.0f}]" if len(v) else "—"


def npct(mask, n):
    k = int(np.asarray(mask).sum())
    return f"{k} ({100 * k / n:.1f})"


def race_category(r) -> str:
    ticked = [lab for col, lab in RACE if r[col] == 1]
    if len(ticked) == 0:
        return "Not reported"
    if len(ticked) > 1:
        return "More than one race"
    return ticked[0]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-file", default="cohort_definition_revised.csv")
    ap.add_argument("--out", default="demographics_by_cohort_revised.csv")
    args = ap.parse_args()
    cols = ["PATNO", "EVENT_ID"] + [c for c, _ in RACE] + NUM + OTHER
    df = pd.read_csv(CHECKPOINT, usecols=cols, low_memory=False)
    df["_r"] = dc.visit_rank(df["EVENT_ID"])
    df = df.sort_values(["PATNO", "_r"], kind="mergesort")
    base = df.groupby("PATNO", sort=True)[[c for c in cols if c not in ("PATNO", "EVENT_ID")]].first()

    coh = pd.read_csv(HERE / args.cohort_file).set_index("PATNO")
    d = coh.join(base, how="left")
    assert d["DEMO_SEX"].notna().all(), "cohort participants missing from checkpoint"
    d["race_cat"] = d.apply(race_category, axis=1)

    # age at diagnosis cross-check (C1 only)
    bd = pd.to_datetime(d["DEMO_BIRTHDT"], format="%m/%Y", errors="coerce")
    dx = pd.to_datetime(d["PD-DIAG_PDDXDT"], format="%m/%Y", errors="coerce")
    d["agedx_raw"] = (dx - bd).dt.days / 365.25
    c1 = d[d.group == "C1_PD"]
    both = c1[["COMPUTE_AGEDIAG", "agedx_raw"]].dropna()
    diff = (both.COMPUTE_AGEDIAG - both.agedx_raw).abs()
    print("Age-at-diagnosis check (C1): COMPUTE_AGEDIAG vs (diagnosis date - birth date)")
    print(f"  comparable: {len(both)} / {len(c1)}   median |diff| {diff.median():.2f} y   "
          f"max {diff.max():.2f} y   within 1 year: {100 * (diff <= 1).mean():.1f}%")

    race_order = [lab for _, lab in RACE] + ["More than one race", "Not reported"]
    rows, miss = {}, {}
    for key, label in COHORTS:
        x = d[d.group == key]
        n = len(x)
        a = pd.to_numeric(x["AGE_AGE-AT-VISIT"], errors="coerce")
        r = {"n": str(n),
             "Age, mean (SD)": ms(a), "Age, median [IQR]": med(a),
             "Age, range": f"{a.min():.0f}–{a.max():.0f}",
             "Female, n (%)": npct(x.DEMO_SEX == 0, n), "Male, n (%)": npct(x.DEMO_SEX == 1, n)}
        counts = x["race_cat"].value_counts()
        assert counts.sum() == n
        for lab in race_order:
            if lab in counts.index or lab in ("White", "Black", "Asian"):
                r[f"Race: {lab}, n (%)"] = npct(x["race_cat"] == lab, n)
        r.update({
            # Ethnicity is one three-option question (1 Yes / 0 No / 2 unknown or
            # prefer not to answer), so all three rows are shown and the block sums to n.
            "Hispanic or Latino ethnicity, n (%)": npct(x.DEMO_HISPLAT == 1, n),
            "Not Hispanic or Latino, n (%)": npct(x.DEMO_HISPLAT == 0, n),
            "Ethnicity unknown or declined, n (%)": npct(x.DEMO_HISPLAT == 2, n),
            **{f"Ancestry: {lab} descent, n (%)": npct(x[col] == 1, n)
               for col, lab in ANCESTRY},
            **{f"Ancestry: {lab} unknown or declined, n (%)": npct(x[col] == 2, n)
               for col, lab in ANCESTRY},
            "Education, years, mean (SD)": ms(x["SOCIO_EDUCYRS"]),
            "MoCA total, mean (SD)": ms(x["MoCA_MCATOT"]),
            "MDS-UPDRS Part III, mean (SD)": ms(x["UPDRS-III_NP3TOT"]),
            "Age at PD diagnosis, mean (SD)": ms(x["COMPUTE_AGEDIAG"]) if key == "C1_PD" else "—",
            "UPSIT total, mean (SD)": ms(x["UPSIT_TOTAL-CORRECT"]),
            "UPSIT ≤15th percentile (hyposmic), n (%)": npct(x.hyposmia == 1, n),
            "SAA positive, n (%)": npct(x.saa_positive == 1, n),
            "RBDSQ, median [IQR]": med(x["rbdsq"]),
            "UPSIT administered in clinic, n (%)": npct(x["UPSIT_UPSIT-SOURCE"] == "Clinical Site", n),
        })
        rows[label] = r
        miss[label] = {v: int(pd.to_numeric(x[v], errors="coerce").isna().sum())
                       for v in NUM + ["DEMO_HISPLAT"]}
        miss[label]["UPSIT_UPSIT-SOURCE"] = int(x["UPSIT_UPSIT-SOURCE"].isna().sum())  # text column
        miss[label]["race not reported"] = int((x["race_cat"] == "Not reported").sum())
        # Ethnicity and ancestry are never null, but code 2 = "unknown or prefer not to
        # answer" is effectively unknown and would otherwise be invisible here.
        miss[label]["DEMO_HISPLAT unknown/declined (code 2)"] = int((x.DEMO_HISPLAT == 2).sum())
        for col, lab in ANCESTRY:
            miss[label][f"{col} unknown/declined (code 2)"] = int((x[col] == 2).sum())

    t = pd.DataFrame(rows).fillna("0 (0.0)")
    t.to_csv(HERE / args.out)
    m = pd.DataFrame(miss).astype(object)
    m.loc["COMPUTE_AGEDIAG"] = m.loc["COMPUTE_AGEDIAG"].where(m.columns == "C1 PD", "n/a")
    pd.set_option("display.width", 200)
    print("\n" + t.to_string())
    print("\nmissing values per cohort:\n" + m.to_string())
    print(f"\nwrote {HERE/args.out}")


if __name__ == "__main__":
    main()
