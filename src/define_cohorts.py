#!/usr/bin/env python3
"""Define the three-cohort SAA/UPSIT analysis sample and check the prepared PPMI table.

Cohorts (mutually exclusive):
    C1_PD    : clinically defined PD    (COHORT-DEFINITION == "Parkinson's Disease")
    C2_iRBD  : isolated RBD             (COHORT-DEFINITION == "Prodromal" & ENRLRBD == 1)
    C3_CTRL  : hyposmia-enriched ctrls  (everyone else: not PD, not the RBD arm, not genetic)

Cohort assignment:
  * C2 is defined by the PPMI prodromal RBD enrolment arm (ENRLRBD == 1). PPMI
    requires polysomnography-confirmed RBD for entry to that arm; the PPMI files used
    here have no polysomnography table, so ENRLRBD is the operational criterion.
  * C3 is the control cohort in full: participants with neither PD nor RBD, including
    those whose only risk factor is hyposmia and those with no identified risk factor.
    The PPMI hyposmia-arm prodromal participants are therefore controls by design;
    PPMI's own "Healthy Control" label (80 of the 1117) only describes C3's composition.
  * RBDSQ (Stiasny-Kolster 2007) is computed for description only (Table 1); it does
    not drive assignment.
  * Participants enrolled through a genetic-risk pathway (LRRK2/GBA/SNCA/PRKN/PINK1/
    other) are excluded from every cohort. They are not "hyposmia-only or no risk
    factor", so they cannot sit in C3, and monogenic PD has a distinct olfactory
    phenotype (PRKN/PINK1 carriers often keep normal smell), which would distort the
    evaluation of a smell test in C1.

Inclusion funnel:
    1. dataset == "PPMI"                  (in-person study)
    2. definitive SAA result              (SAA-Status-bin in {0,1})
    3. has UPSIT total                    (UPSIT_TOTAL-CORRECT not null)
    4. first UPSIT is the Revised form    (UPSIT_UPSITFORM == 2). The Original form (form 1,
                                           used almost only at non-US-English sites) has
                                           partly different odours and answer options, so
                                           item-level data from the two forms are not pooled.
    5. hyposmia classifiable              (HYPOSMIA in {0,1}, i.e. aged >= 50 at the first
                                           UPSIT; the age/sex norm table starts at 50)
    6. assignable cohort definition       (drops SWEDD / missing COHORT-DEFINITION)
    7. not genetic-risk enrolled

Hyposmia
--------
`hyposmia` is the checkpoint's HYPOSMIA flag (age/sex cut-offs, prepare_ppmi_data.py)
at the same visit as the UPSIT total used as the predictor (the earliest visit with a
UPSIT). Here the flag is used only for inclusion step 5; the hyposmic label in the
analysis datasets is PPMI's own percentile <= 15th (build_datasets.py).

Expected result:
    funnel 8483 -> 3650 SAA -> 2280 UPSIT -> 1924 Revised form -> 1875 aged >= 50
           -> 1875 assignable -> 1848 not genetic-risk enrolled
    C1_PD    n =  442   (397 SAA+ /  45 SAA-)
    C2_iRBD  n =  289   (201 SAA+ /  88 SAA-)
    C3_CTRL  n = 1117   (708 SAA+ / 409 SAA-)    80 carry the PPMI "Healthy Control" label
    TOTAL    n = 1848

Usage (run_all.sh step 2):
    python define_cohorts.py

It checks that the checkpoint classifies hyposmia for fractional ages in the last year
of each age band (half-open bands), exiting with an error otherwise, since the counts
above would not reproduce; then it prints the inclusion funnel and the cohort sizes.
build_split_registry.py, build_datasets.py, make_table1.py and make_tables.py import
the functions below.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── Column map (single source of truth) ─────────────────────────────────────────
COL = {
    "patno":     "PATNO",
    "event":     "EVENT_ID",
    "dataset":   "dataset",
    "cohortdef": "PART-STAT_COHORT-DEFINITION",
    "enrlrbd":   "PART-STAT_ENRLRBD",
    "enrlhpsm":  "PART-STAT_ENRLHPSM",
    "hyposmia":  "HYPOSMIA",
    "saa_bin":   "SAA_SAA-Status-bin",   # 1 = Positive, 0 = Negative, NaN = no result
    "upsit":     "UPSIT_TOTAL-CORRECT",
    "form":      "UPSIT_UPSITFORM",      # 1 = Original UPSIT (non-US languages), 2 = Revised
    "age":       "AGE_AGE-AT-VISIT",     # only used by the checkpoint check
    "sex":       "DEMO_SEX",             # only used by the checkpoint check
}

# Last year of each age band of the hyposmia table. With closed bands, a fractional age
# in any of these years (e.g. 64.5) would match no band and HYPOSMIA would be NaN.
_BAND_END_YEARS = (54, 59, 64, 69, 74, 79)

PD_LABEL = "Parkinson's Disease"
PRODROMAL_LABEL = "Prodromal"
ASSIGNABLE_DEFS = {PD_LABEL, PRODROMAL_LABEL, "Healthy Control"}

# Genetic-risk enrolment flags. ENRLSRDC (sporadic de-novo) and ENRLNORM are NOT
# genetic and are deliberately absent.
GENETIC_FLAGS = [
    "PART-STAT_ENRLLRRK2",
    "PART-STAT_ENRLGBA",
    "PART-STAT_ENRLSNCA",
    "PART-STAT_ENRLPRKN",
    "PART-STAT_ENRLPINK1",
    "PART-STAT_ENRLOTHGV",
]

# ── RBDSQ (Stiasny-Kolster 2007), 13 scored items, range 0-13, cut-off >= 5 ─────
# Items 1-5, 6.1-6.4, 7, 8, 9 are single yes/no questions.
RBDSQ_ITEMS = [
    "RBD-REM_DRMVIVID",   # 1    vivid dreams
    "RBD-REM_DRMAGRAC",   # 2    aggressive/action-packed dreams
    "RBD-REM_DRMNOCTB",   # 3    dream content matches nocturnal behaviour
    "RBD-REM_SLPLMBMV",   # 4    limbs move during sleep
    "RBD-REM_SLPINJUR",   # 5    self-injury or injury to bed partner
    "RBD-REM_DRMVERBL",   # 6.1  speaking/shouting/swearing
    "RBD-REM_DRMFIGHT",   # 6.2  sudden limb movements, fighting
    "RBD-REM_DRMUMV",     # 6.3  gestures, complex movements
    "RBD-REM_DRMOBJFL",   # 6.4  objects falling from bedside
    "RBD-REM_MVAWAKEN",   # 7    movements wake me up
    "RBD-REM_DRMREMEM",   # 8    remember dream content
    "RBD-REM_SLPDSTRB",   # 9    sleep is disturbed
]
# Item 10 = presence of a known neurological disorder; scores 1 if ANY is flagged.
# NB: PPMI's list includes depression, which makes item 10 fire more often than
# the original instrument intends.
RBDSQ_NEURO = [
    "RBD-REM_STROKE", "RBD-REM_HETRA", "RBD-REM_PARKISM", "RBD-REM_RLS",
    "RBD-REM_NARCLPSY", "RBD-REM_DEPRS", "RBD-REM_EPILEPSY", "RBD-REM_BRNINFM",
    "RBD-REM_CNSOTH",
]


def resolve_input(path_arg):
    """Accept the checkpoint path as given (absolute or relative to cwd) or relative to src/."""
    cands = [Path(path_arg)]
    if not Path(path_arg).is_absolute():
        here = Path(__file__).resolve().parent
        cands += [here / path_arg]
    for c in cands:
        if c.exists():
            return c
    raise SystemExit(
        "could not locate the prepared PPMI checkpoint; tried:\n  " + "\n  ".join(str(c) for c in cands)
    )


def visit_rank(event_id):
    """Order visits so that 'first non-null' genuinely means earliest visit.

    BLSC (baseline/screening) sorts first, then V02..V21 numerically. Anything
    unrecognised sorts last rather than silently jumping the queue.
    """
    s = event_id.astype("string").str.upper()
    rank = pd.Series(9999, index=event_id.index, dtype="int64")
    rank[s.isin(["BLSC", "BL", "SC"])] = 0
    vnum = s.str.extract(r"^V(\d+)$", expand=False)
    has_v = vnum.notna()
    rank[has_v] = pd.to_numeric(vnum[has_v]).astype("int64")
    return rank


def score_rbdsq(df):
    """RBDSQ total (0-13). NaN unless all 12 core items present."""
    items = df[RBDSQ_ITEMS].apply(pd.to_numeric, errors="coerce")
    complete = items.notna().all(axis=1)

    core = items.sum(axis=1).where(complete)
    neuro = df[RBDSQ_NEURO].apply(pd.to_numeric, errors="coerce")
    item10 = (neuro.max(axis=1).fillna(0) > 0).astype("int64")

    return (core + item10).where(complete)


def first_non_null(s):
    s = s.dropna()
    return s.iloc[0] if len(s) else np.nan


def check_checkpoint(df):
    """Check that HYPOSMIA is classified for fractional ages at the end of each age band.

    Returns (n_band_end_rows, n_band_end_rows_missing_hyposmia). On a checkpoint from
    prepare_ppmi_data.py the second number is 0.
    """
    age = pd.to_numeric(df[COL["age"]], errors="coerce")
    sex = pd.to_numeric(df[COL["sex"]], errors="coerce")
    upsit = pd.to_numeric(df[COL["upsit"]], errors="coerce")
    scorable = upsit.notna() & sex.notna() & age.notna() & (df[COL["dataset"]] == "PPMI")
    in_gap = (scorable & (age % 1 != 0)
              & np.floor(age).isin([float(y) for y in _BAND_END_YEARS]))
    return int(in_gap.sum()), int((in_gap & df[COL["hyposmia"]].isna()).sum())


def build_participant_level(path):
    """Collapse the longitudinal file to one row per PATNO for the fields we need.

    Returns (participant table, check_checkpoint result).
    """
    needed = (list(COL.values()) + GENETIC_FLAGS + RBDSQ_ITEMS + RBDSQ_NEURO)
    available = pd.read_csv(path, nrows=0).columns
    missing = [c for c in needed if c not in available]
    if missing:
        raise SystemExit(f"input is missing expected columns: {missing}")

    df = pd.read_csv(path, usecols=needed, low_memory=False)

    check = check_checkpoint(df)

    # Explicit visit ordering: makes "baseline" a property of the code rather than
    # an accident of row order in the input file.
    df["_rank"] = visit_rank(df[COL["event"]])
    df = df.sort_values([COL["patno"], "_rank"], kind="mergesort")

    df["_rbdsq"] = score_rbdsq(df)

    # Hyposmia and form are read from the participant's FIRST UPSIT ROW, not as each
    # column's own first non-null value: someone under 50 at that visit has no
    # hyposmia there, and a first-non-null would borrow a later visit's value.
    first_up = (df[df[COL["upsit"]].notna()]
                .groupby(COL["patno"], sort=True).head(1).set_index(COL["patno"]))

    g = df.groupby(COL["patno"], sort=True)
    P = pd.DataFrame({
        "dataset":         g[COL["dataset"]].apply(first_non_null),
        "cohortdef":       g[COL["cohortdef"]].apply(first_non_null),
        "enrlrbd":         g[COL["enrlrbd"]].max(),        # ever flagged RBD-enrolled
        "enrlhpsm":        g[COL["enrlhpsm"]].max(),       # ever flagged hyposmia-enrolled
        # Same visit as `upsit`. See "Hyposmia" in the module docstring.
        "hyposmia":        first_up[COL["hyposmia"]],
        "saa_bin":         g[COL["saa_bin"]].apply(first_non_null),
        "upsit":           first_up[COL["upsit"]],
        "upsit_form":      first_up[COL["form"]],
        "rbdsq":           g["_rbdsq"].apply(first_non_null),
    })
    for flag in GENETIC_FLAGS:
        P[flag.replace("PART-STAT_", "").lower()] = g[flag].max()

    gen_cols = [f.replace("PART-STAT_", "").lower() for f in GENETIC_FLAGS]
    P["genetic_carrier"] = (P[gen_cols] == 1).any(axis=1).astype(int)

    P.index.name = "PATNO"
    return P, check


def apply_inclusion(P):
    """Return the analytic sample plus a step-by-step funnel (see the module docstring).

    Only the Revised-UPSIT sample is defined: the Revised-form step is always applied.
    """
    funnel = [("all PATNO in file", len(P))]

    s = P[P["dataset"] == "PPMI"]
    funnel.append(("dataset == PPMI", len(s)))

    s = s[s["saa_bin"].notna()]
    funnel.append(("+ definitive SAA (Pos/Neg)", len(s)))

    s = s[s["upsit"].notna()]
    funnel.append(("+ has UPSIT total", len(s)))

    s = s[s["upsit_form"] == 2]
    funnel.append(("+ baseline UPSIT is the Revised form", len(s)))

    s = s[s["hyposmia"].notna()]
    funnel.append(("+ hyposmia classifiable", len(s)))

    # SWEDD or a missing cohort definition would otherwise fall through to C3 (none
    # on this release).
    s = s[s["cohortdef"].isin(ASSIGNABLE_DEFS)]
    funnel.append(("+ assignable cohort definition", len(s)))

    s = s[s["genetic_carrier"] == 0]
    funnel.append(("+ not genetic-risk enrolled", len(s)))

    return s.copy(), funnel


def assign_cohort(s):
    """Add a mutually-exclusive `cohort` label. C3 is the residual."""
    is_pd = s["cohortdef"] == PD_LABEL
    is_irbd = (s["cohortdef"] == PRODROMAL_LABEL) & (s["enrlrbd"] == 1)
    s["cohort"] = np.where(is_pd, "C1_PD",
                  np.where(is_irbd, "C2_iRBD", "C3_CTRL"))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    import paths
    ap.add_argument("--input", default=str(paths.CHECKPOINT),
                    help="path to the prepared PPMI checkpoint")
    args = ap.parse_args()

    path = resolve_input(args.input)
    print(f"input: {path}\n")

    P, (n_gap, n_gap_na) = build_participant_level(path)

    print("── Checkpoint check: hyposmia age bands ─────────")
    print(f"  PPMI rows with a UPSIT and a fractional age in the last year of an age band "
          f"({', '.join(str(y) for y in _BAND_END_YEARS)}): {n_gap}")
    if n_gap_na:
        print(f"  of those, HYPOSMIA is missing for {n_gap_na}")
        print("  => this checkpoint is not consistent with src/prepare_ppmi_data.py; "
              "re-run that script\n     before the cohort steps.")
        return 1
    print("  of those, HYPOSMIA is missing for 0  => OK")

    s, funnel = apply_inclusion(P)
    s = assign_cohort(s)
    print("\n── Inclusion funnel ──────────────────────────────")
    for label, n in funnel:
        print(f"  {n:6d}  {label}")
    print("\n── Cohorts (SAA+ / SAA-) ─────────────────────────")
    for c in ("C1_PD", "C2_iRBD", "C3_CTRL"):
        d = s[s["cohort"] == c]
        print(f"  {c:8s} n = {len(d):4d}   ({int((d['saa_bin'] == 1).sum())} / {int((d['saa_bin'] == 0).sum())})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
