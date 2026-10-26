"""Build the participant-level split registry (Discovery / Validation / evaluation).

Input:  checkpoint/ppmi_checkpoint.csv (prepare_ppmi_data.py)
Output: data/split_registry_c123r.csv          one row per participant
        data/split_registry_c123r_summary.csv  counts per cohort and split

Cohorts and the inclusion funnel come from define_cohorts.py, so there is
one implementation (Revised UPSIT only, genetic-risk enrolled excluded):
    C1_PD    clinically defined PD
    C2_iRBD  prodromal RBD enrolment arm (ENRLRBD == 1)
    C3_CTRL  everyone else -- hyposmia-enriched controls, the development cohort

The smell panel is developed in C3 and evaluated in C1 and C2:
    C3_CTRL  -> Discovery / Validation split (60/40; internal validation)
    C1_PD    -> evaluation only, never in training
    C2_iRBD  -> evaluation only, never in training
The C3 split is stratified on SAA status x sex x age_bin x UPSIT administration
mode. Mode is included because about 91% of C3 took the UPSIT remotely while about
98% of C1/C2 took it in clinic, and within C3 the two modes differ substantially
(mean UPSIT 30.1 clinic vs 21.7 remote); stratifying keeps the split balanced on it.

Up to 2 missing UPSIT items are tolerated (build_datasets.py imputes them);
no participant in this release is missing more than 2.

run_all.sh step 2:   python build_split_registry.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

DATA_DIR = paths.DATA

# Import the single source of truth for cohort assignment.
import define_cohorts as dc  # noqa: E402

CHECKPOINT = paths.CHECKPOINT
REGISTRY_PATH = DATA_DIR / "split_registry_c123r.csv"
SUMMARY_PATH = DATA_DIR / "split_registry_c123r_summary.csv"

UPSIT_CORRECT_COLUMNS = [f"UPSIT_SCENT-{i:02d}-CORRECT" for i in range(1, 41)]
UPSIT_RESPONSE_COLUMNS = [f"UPSIT_SCENT-{i:02d}-RESPONSE" for i in range(1, 41)]

SAA_STATUS_COL = "SAA_SAA-Status-bin"
SEX_COL = "DEMO_SEX"
AGE_COL = "AGE_AGE-AT-VISIT"
UPSIT_TOTAL_COL = "UPSIT_TOTAL-CORRECT"
UPSIT_FORM_COL = "UPSIT_UPSITFORM"
UPSIT_SOURCE_COL = "UPSIT_UPSIT-SOURCE"
UPSIT_IMPUTED_COL = "UPSIT_IMPUTED-DATA"
DATASET_COL = "dataset"
COHORT_DEF_COL = "PART-STAT_COHORT-DEFINITION"

MAX_MISSING_ITEMS = 2
DEVELOPMENT_COHORT = "C3_CTRL"
EVALUATION_COHORTS = ("C1_PD", "C2_iRBD")


def add_age_bin(age: pd.Series) -> pd.Series:
    bins = [-np.inf, 49, 59, 69, 79, np.inf]
    labels = ["<50", "50-59", "60-69", "70-79", "80+"]
    return pd.cut(pd.to_numeric(age, errors="coerce"), bins=bins, labels=labels)


def load_baseline_upsit(path: Path) -> pd.DataFrame:
    """One row per PATNO: the earliest visit carrying a UPSIT, with items + covariates.

    Uses dc.visit_rank so "baseline" means the same visit the cohort script used to
    pick UPSIT_TOTAL-CORRECT and HYPOSMIA. Reads only the columns needed.
    """
    cols = (["PATNO", "EVENT_ID", DATASET_COL, SAA_STATUS_COL, SEX_COL, AGE_COL,
             UPSIT_TOTAL_COL, UPSIT_FORM_COL, UPSIT_SOURCE_COL, UPSIT_IMPUTED_COL,
             COHORT_DEF_COL, "HYPOSMIA"]
            + UPSIT_CORRECT_COLUMNS + UPSIT_RESPONSE_COLUMNS)
    available = pd.read_csv(path, nrows=0).columns
    missing = [c for c in cols if c not in available]
    if missing:
        raise SystemExit(f"checkpoint is missing expected columns: {missing}")

    df = pd.read_csv(path, usecols=cols, low_memory=False)
    df["_rank"] = dc.visit_rank(df["EVENT_ID"])
    df = df[df[UPSIT_TOTAL_COL].notna()].sort_values(["PATNO", "_rank"], kind="mergesort")
    base = df.groupby("PATNO", sort=True).head(1).set_index("PATNO")
    base["n_missing_items"] = base[UPSIT_CORRECT_COLUMNS].isna().sum(axis=1)
    return base


def build_master(checkpoint: Path) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Cohort labels (from define_cohorts) joined to baseline item data."""
    P, (n_gap, n_gap_na) = dc.build_participant_level(checkpoint)
    if n_gap_na:
        raise SystemExit(
            f"checkpoint leaves hyposmia unclassified for {n_gap_na} rows with a fractional "
            "age at an age-band boundary. Re-run prepare_ppmi_data.py before building the registry."
        )
    cohorts, funnel = dc.apply_inclusion(P)
    cohorts = dc.assign_cohort(cohorts)

    base = load_baseline_upsit(checkpoint)
    # Drop anything the cohort frame already carries, to avoid duplicate columns.
    keep = [c for c in base.columns
            if c not in ("EVENT_ID", "_rank", SAA_STATUS_COL, COHORT_DEF_COL, "HYPOSMIA")
            and c not in cohorts.columns]
    master = cohorts.join(base[keep], how="left")

    # Eligibility for panel work: item vector usable and covariates present.
    master["n_missing_items"] = master["n_missing_items"].fillna(40)
    master["eligible_panel"] = (
        (master["n_missing_items"] <= MAX_MISSING_ITEMS)
        & master[SEX_COL].notna()
        & master[AGE_COL].notna()
    )
    master["age_bin"] = add_age_bin(master[AGE_COL])
    master["upsit_mode"] = master[UPSIT_SOURCE_COL].fillna("unknown")
    master["role"] = np.where(master["cohort"].eq(DEVELOPMENT_COHORT),
                              "development", "evaluation")
    return master, funnel


def assign_splits(master: pd.DataFrame, validation_fraction: float = 0.4,
                  seed: int = 42) -> pd.DataFrame:
    """Split WITHIN the development cohort only. C1/C2 are evaluation in full.

    Stratified on SAA x sex x age_bin x upsit_mode. Strata of size 1 are assigned
    probabilistically so tiny strata do not systematically land in discovery.
    """
    out = master.copy()
    out["split"] = np.where(out["cohort"].eq(DEVELOPMENT_COHORT), "discovery", "evaluation")
    out["split_stratum"] = pd.NA

    dev = out[out["cohort"].eq(DEVELOPMENT_COHORT) & out["eligible_panel"]]
    stratum = (dev["saa_bin"].astype("Int64").astype(str) + "|"
               + dev[SEX_COL].astype("Int64").astype(str) + "|"
               + dev["age_bin"].astype(str) + "|" + dev["upsit_mode"].astype(str))
    out.loc[dev.index, "split_stratum"] = stratum

    rng = np.random.default_rng(seed)
    validation: set = set()
    for _, idx in stratum.groupby(stratum, sort=True):
        pat = rng.permutation(idx.index.to_numpy())
        n = len(pat)
        if n == 1:
            k = int(rng.random() < validation_fraction)
        else:
            k = max(1, min(int(round(n * validation_fraction)), n - 1))
        validation.update(pat[:k])
    out.loc[out.index.isin(validation), "split"] = "validation"
    return out


def summarize(reg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cohort in ["C1_PD", "C2_iRBD", "C3_CTRL"]:
        for split in ["discovery", "validation", "evaluation"]:
            d = reg[reg["cohort"].eq(cohort) & reg["split"].eq(split)]
            if d.empty:
                continue
            e = d[d["eligible_panel"]]
            rows.append({
                "cohort": cohort,
                "role": d["role"].iloc[0],
                "split": split,
                "n": len(d),
                "n_eligible_panel": len(e),
                "saa_pos": int((e["saa_bin"] == 1).sum()),
                "saa_neg": int((e["saa_bin"] == 0).sum()),
                "hyposmic": int((e["hyposmia"] == 1).sum()),
                "normosmic": int((e["hyposmia"] == 0).sum()),
                "clinic_upsit": int((e["upsit_mode"] == "Clinical Site").sum()),
                "remote_upsit": int((e["upsit_mode"] == "Remote").sum()),
                "age_mean": round(float(e[AGE_COL].mean()), 1) if len(e) else np.nan,
                "pct_female": round(100 * float((e[SEX_COL] == 0).mean()), 1) if len(e) else np.nan,
            })
    return pd.DataFrame(rows)


def validate(reg: pd.DataFrame) -> None:
    """Fail loudly rather than emit a subtly wrong registry."""
    dev = reg[reg["cohort"].eq(DEVELOPMENT_COHORT)]
    ev = reg[reg["cohort"].isin(EVALUATION_COHORTS)]
    assert set(ev["split"]) <= {"evaluation"}, "C1/C2 must be evaluation-only"
    assert set(dev["split"]) <= {"discovery", "validation"}, "C3 must be discovery/validation"
    tr = set(reg.index[reg["split"].eq("discovery")])
    te = set(reg.index[reg["split"].eq("validation")])
    assert not tr & te, "PATNO overlap between discovery and validation"
    assert not tr & set(ev.index), "training PATNOs leaked into an evaluation cohort"
    assert reg.index.is_unique, "duplicate PATNO in registry"
    # both SAA classes must survive in each development split
    for s in ["discovery", "validation"]:
        d = reg[reg["split"].eq(s) & reg["eligible_panel"]]
        assert (d["saa_bin"] == 1).sum() > 0 and (d["saa_bin"] == 0).sum() > 0, \
            f"{s} split lacks one SAA class"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", default=str(CHECKPOINT))
    ap.add_argument("--validation-fraction", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"checkpoint: {args.checkpoint}")
    master, funnel = build_master(Path(args.checkpoint))
    print("\ncohort inclusion funnel (from define_cohorts):")
    for label, n in funnel:
        print(f"  {n:6d}  {label}")

    reg = assign_splits(master, args.validation_fraction, args.seed)
    validate(reg)

    print("\npanel eligibility (<= 2 missing items, sex + age present):")
    print(f"  eligible {int(reg['eligible_panel'].sum())} / {len(reg)}")
    inelig = reg[~reg["eligible_panel"]]
    if len(inelig):
        print(f"  excluded by cohort: {inelig['cohort'].value_counts().to_dict()}")
        print(f"  missing-item counts: {inelig['n_missing_items'].value_counts().to_dict()}")

    print("\nUPSIT form at baseline (1 = Original, 2 = Revised):")
    print(f"  {reg[UPSIT_FORM_COL].value_counts(dropna=False).to_dict()}")

    summary = summarize(reg)
    print("\nregistry summary:")
    print(summary.to_string(index=False))

    out_cols = ["cohort", "role", "split", "split_stratum", "eligible_panel",
                "saa_bin", "hyposmia", "upsit", "rbdsq",
                "n_missing_items", "upsit_mode", "age_bin", "cohortdef",
                "enrlrbd", "enrlhpsm", "genetic_carrier",
                SEX_COL, AGE_COL, UPSIT_FORM_COL, UPSIT_IMPUTED_COL]
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    reg.reset_index()[["PATNO"] + out_cols].to_csv(REGISTRY_PATH, index=False)
    summary.to_csv(SUMMARY_PATH, index=False)
    print(f"\nwrote {REGISTRY_PATH}")
    print(f"wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
