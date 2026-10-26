#!/usr/bin/env python3
"""Prepare the PPMI table this study uses (the "checkpoint").

Reads the 12 raw PPMI files listed in TIMEPOINT_SOURCES and CROSS_SECTIONAL_SOURCES
below from PPMI_RAW_DIR, each named <name>_{date}.csv as downloaded from PPMI, and
writes one row per participant and visit to OUTPUT_DIR/checkpoint/ppmi_checkpoint.csv.

Vital_Signs and Clinical_Diagnosis contribute no analysed variable. They are read
because they define which (participant, visit) rows exist, and so the first two boxes
of Figure 1 (8,483 participants; 4,833 without an αsyn-SAA result).

Steps: (1) load each file, prefix its columns, drop Inconclusive SAA rows and
duplicate (PATNO, visit) rows, outer-merge; (2) consolidate screening/baseline into
BLSC, compute age at diagnosis, keep one UPDRS-III per visit (ON before OFF), bucket visits;
(3) inner-merge visit-level and participant-level tables, fill missing age at visit
from enrolment age, derive the hyposmia flag from the age/sex table (half-open age
bands), and back-fill each participant's first definitive SAA result to baseline when
the baseline result is missing (21 participants of the final cohort).

Before step 1, the SHA-256 of each raw file is compared with expected/
ppmi_raw_files.sha256; a file that differs from the PPMI release used for the paper
gives a warning, not an error.

run_all.sh step 1:   python prepare_ppmi_data.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
pd.options.mode.chained_assignment = None  # suppress SettingWithCopyWarning

# (file name without _{date}.csv, column prefix, is_saa) -- visit-level sources, in merge order
TIMEPOINT_SOURCES = [
    ("Age_at_visit",                                        "AGE",       False),
    ("MDS-UPDRS_Part_III",                                  "UPDRS-III", False),
    ("Montreal_Cognitive_Assessment__MoCA_",                "MoCA",      False),
    ("REM_Sleep_Behavior_Disorder_Screening_Questionnaire", "RBD-REM",   False),
    ("SAA_Biospecimen_Analysis_Results",                    "SAA",       True),
    ("University_of_Pennsylvania_Smell_Identification_Test_UPSIT", "UPSIT", False),
    ("Vital_Signs",                                         "VITAL",     False),
    ("Clinical_Diagnosis",                                  "CLIN-DIAG", False),
]
# (file name without _{date}.csv, column prefix) -- participant-level sources, in merge order
CROSS_SECTIONAL_SOURCES = [
    ("Demographics",          "DEMO"),
    ("PD_Diagnosis_History",  "PD-DIAG"),
    ("Socio-Economics",       "SOCIO"),
    ("Participant_Status",    "PART-STAT"),
]

YEARLY_DICT = {
    "BLSC": ["BL", "SC"],
    "V02": ["V02"],          # 6-month follow-up (some PPMI subgroups)
    "V03": ["V03"],          # 9-month early follow-up (PPMI)
    "V04": ["V04"],
    "V05": ["V05"],
    "V06": ["V06"],
    "V07": ["V07"],
    "V08": ["V08"],
    "V09": ["V09"],
    "V10": ["V10"],
    "V11": ["V11"],
    "V12": ["V12"],
    "V13": ["V13"],
    "V14": ["V14"],
    "V15": ["V15"],
    "V16": ["V16"],
    "V17": ["V17"],
    "V18": ["V18"],
    "V19": ["V19"],
    "V20": ["V20"],
    "V21": ["V21"],
}


def replace_underscores(col_name: str) -> str:
    """
    Column naming convention:
      {DOMAIN}_{ITEM-SUBITEM}  (first underscore = domain separator; rest → hyphens)
    e.g. 'UPDRS_III_NP3TOT' → 'UPDRS_III-NP3TOT'
    This keeps domain lookups stable while avoiding multi-underscore ambiguity.
    """
    parts = col_name.split("_", 1)
    if len(parts) == 2:
        return parts[0] + "_" + parts[1].replace("_", "-")
    return col_name


def _load_prefix(path: Path, prefix: str, is_saa: bool = False) -> pd.DataFrame:
    """
    Load a single CSV and prepare it for the outer-merge into the longitudinal table.
    - Renames the SAA visit column (CLINICAL_EVENT → EVENT_ID) and drops Inconclusive rows.
    - Assigns EVENT_ID = 'BL' for cross-sectional files that have no visit column.
    - Deduplicates by (PATNO, EVENT_ID) keeping the first row — rare but can happen
      when a patient has two entries for the same visit (re-assessments, data entry).
    - Prefixes all non-key columns with {prefix}_ so merging multiple sources produces
      unambiguous column names (e.g. MoCA_MCATOT, UPDRS-III_NP3TOT).
    """
    df = pd.read_csv(path, low_memory=False)
    if is_saa:
        if "CLINICAL_EVENT" in df.columns:
            df = df.rename(columns={"CLINICAL_EVENT": "EVENT_ID"})
        df = df[df["SAA_Status"] != "Inconclusive"]
    if "EVENT_ID" not in df.columns:
        df["EVENT_ID"] = "BL"
    df = df.drop_duplicates(subset=["PATNO", "EVENT_ID"], keep="first")
    df.columns = [
        f"{prefix}_{c}" if c not in ("PATNO", "EVENT_ID") else c
        for c in df.columns
    ]
    return df


def _compute_blsc(cs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Consolidate SC (screening), BL (baseline), and TRANS (transition) rows into a
    single 'BLSC' row per patient with SC > BL > TRANS priority.

    Why three separate visits?  PPMI recruits participants at a screening visit (SC),
    then re-assesses at baseline (BL) ≈ 6 weeks later.  'TRANS' is an administrative
    transition row for patients who switched protocol cohorts.  Clinically they all
    represent the same pre-treatment assessment point, so we merge them.

    Priority rule: first non-null value wins within the priority order SC → BL → TRANS.
    """
    priority = ["SC", "BL", "TRANS"]
    relevant = cs_df[cs_df["EVENT_ID"].isin(priority)].copy()
    relevant["EVENT_ID"] = pd.Categorical(relevant["EVENT_ID"], categories=priority, ordered=True)
    relevant = relevant.sort_values("EVENT_ID")
    blsc = relevant.groupby("PATNO", as_index=False).first()
    blsc["EVENT_ID"] = "BLSC"
    return blsc


def _get_age_at_diagnosis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute COMPUTE_AGEDIAG (age at PD diagnosis) from birth date and diagnosis date.
    Both date columns ('DEMO_BIRTHDT', 'PD-DIAG_PDDXDT') are in 'MM/YYYY' format, so
    they are parsed as first-of-month and the day difference is converted to
    fractional years.
    """
    dx_col = "PD-DIAG_PDDXDT"
    bd_col = "DEMO_BIRTHDT"
    if dx_col not in df.columns or bd_col not in df.columns:
        return df
    aux = df[[bd_col, dx_col]].copy()
    aux[bd_col] = pd.to_datetime(aux[bd_col], format="%m/%Y", errors="coerce")
    aux[dx_col] = pd.to_datetime(aux[dx_col], format="%m/%Y", errors="coerce")
    computed = ((aux[dx_col] - aux[bd_col]).dt.days / 365.25).astype(float)
    # combine_first keeps any existing value and fills only where COMPUTE_AGEDIAG
    # is missing.
    if "COMPUTE_AGEDIAG" in df.columns:
        df["COMPUTE_AGEDIAG"] = df["COMPUTE_AGEDIAG"].combine_first(computed)
    else:
        df["COMPUTE_AGEDIAG"] = computed
    return df


def _split_updrs3_by_state(longitudinal: pd.DataFrame) -> pd.DataFrame:
    """
    One UPDRS-III assessment per (participant, visit), chosen by medication state with
    priority ON > OFF:
      ON : patient was ON dopaminergic medication during assessment
      OFF: patient was OFF medication (≥ 6 h withdrawal in PPMI protocol)
           OR medication state was not recorded (null PD_STATE).

    Null PD_STATE is treated as equivalent to OFF: prodromal participants who are
    not yet on dopaminergic therapy have no medication state recorded, and their
    scores reflect true unmedicated motor function just as documented OFF assessments
    do.

    PATNO is cast to str while combining the two states and cast back afterwards.
    """
    updrs3_cols = [c for c in longitudinal.columns if c.startswith("UPDRS-III")]
    id_cols = ["PATNO", "EVENT_ID"]
    mds_cols = id_cols + updrs3_cols

    longitudinal["UPDRS-III_PDSTATE"] = longitudinal["UPDRS-III_PDSTATE"].str.upper()

    mds = longitudinal[mds_cols].copy()

    def _dedup_state(df: pd.DataFrame) -> pd.DataFrame:
        return (
            df.groupby(["PATNO", "EVENT_ID"], as_index=False)
            .first()
        )

    on_df  = _dedup_state(mds[mds["UPDRS-III_PDSTATE"] == "ON"])
    # OFF includes null PD_STATE: unmedicated prodromal assessments (null) are
    # functionally equivalent to documented OFF assessments.
    off_df = _dedup_state(mds[(mds["UPDRS-III_PDSTATE"] == "OFF") | mds["UPDRS-III_PDSTATE"].isnull()])

    # Priority ON > OFF, vectorised via combine_first.
    # combine_first(other) fills NaN in SELF from OTHER, so SELF has priority.
    # Cast PATNO to str so participant IDs of mixed type would sort without warning.
    all_base_cols = [c for c in updrs3_cols if c != "UPDRS-III_PDSTATE"]

    def _to_str_index(df, cols):
        df = df.copy()
        df["PATNO"] = df["PATNO"].astype(str)
        return df[cols].set_index(["PATNO", "EVENT_ID"])

    off_base = _to_str_index(off_df, ["PATNO", "EVENT_ID"] + [c for c in all_base_cols if c in off_df.columns])
    on_base  = _to_str_index(on_df,  ["PATNO", "EVENT_ID"] + [c for c in all_base_cols if c in on_df.columns])
    merged = on_base.combine_first(off_base).reset_index()
    # Restore the PATNO dtype (the str cast in _to_str_index would otherwise give an
    # int/str mismatch, as all PPMI PATNOs are int64).
    try:
        merged["PATNO"] = merged["PATNO"].astype(mds["PATNO"].dtype)
    except (ValueError, TypeError):
        pass  # keep str if participant IDs are of mixed type

    # Replace UPDRS-III columns in longitudinal
    non_updrs = [c for c in longitudinal.columns if not c.startswith("UPDRS-III")]
    return pd.merge(longitudinal[non_updrs], merged, on=id_cols, how="outer")


def _group_by_year(longitudinal: pd.DataFrame, yearly_dict: dict) -> pd.DataFrame:
    """
    Consolidate visits into harmonised annual timepoints defined by YEARLY_DICT.
    Within each bucket, multiple rows per patient are collapsed to one by taking
    the first non-null value after sorting by the bucket's priority list.
    This ensures that patients assessed at slightly different sub-visits all appear
    at a single canonical timepoint (e.g. BL and SC both become BLSC).
    """
    year_dfs = []
    for key, visit_list in tqdm(yearly_dict.items(), desc="  Bucketing visits"):
        relevant = longitudinal[longitudinal["EVENT_ID"].isin(visit_list)].copy()
        if relevant.empty:
            continue
        relevant["EVENT_ID"] = pd.Categorical(relevant["EVENT_ID"], categories=visit_list, ordered=True)
        relevant = relevant.sort_values("EVENT_ID")
        consolidated = relevant.groupby("PATNO", as_index=False).first()
        consolidated["EVENT_ID"] = key
        year_dfs.append(consolidated)
    return pd.concat(year_dfs, ignore_index=True) if year_dfs else pd.DataFrame(columns=longitudinal.columns)


_HYPOSMIA_THRESHOLDS = {
    # (sex, age_lo, age_hi): upsit_cutoff — sex: 0=female, 1=male
    # age_hi is inclusive of the whole year, i.e. band = [age_lo, age_hi + 1)
    (0, 50, 54): 32, (0, 55, 59): 32, (0, 60, 64): 30,
    (0, 65, 69): 28, (0, 70, 74): 26, (0, 75, 79): 24, (0, 80, 999): 22,
    (1, 50, 54): 30, (1, 55, 59): 28, (1, 60, 64): 26,
    (1, 65, 69): 24, (1, 70, 74): 23, (1, 75, 79): 21, (1, 80, 999): 18,
}


def _compute_hyposmia_vectorised(df: pd.DataFrame) -> pd.Series:
    """Hyposmia flag (1/0) from the age/sex UPSIT cut-offs above; pd.NA when UPSIT, sex
    or age is missing or age is under 50 (the table starts at 50)."""
    upsit = pd.to_numeric(df["UPSIT_TOTAL-CORRECT"], errors="coerce")
    sex = pd.to_numeric(df["DEMO_SEX"], errors="coerce")
    age = pd.to_numeric(df["AGE_AGE-AT-VISIT"], errors="coerce")

    result = pd.array([pd.NA] * len(df), dtype="boolean")
    for (s, lo, hi), cutoff in _HYPOSMIA_THRESHOLDS.items():
        # Half-open bands, `age < hi + 1`, so that fractional ages such as 64.5 fall
        # in a band.
        mask = (sex == s) & (age >= lo) & (age < hi + 1) & upsit.notna() & sex.notna() & age.notna()
        result[mask.values] = upsit[mask] <= cutoff
    return pd.array(result, dtype="Int64")  # integer NA-aware


def _impute_age_from_enroll(df: pd.DataFrame) -> pd.DataFrame:
    """
    Where AGE_AGE-AT-VISIT is missing, impute it from PART-STAT_ENROLL-AGE plus an
    approximate year offset per visit bucket.
    """
    age_col = next((c for c in df.columns if "ENROLL-AGE" in c or "ENROLL_AGE" in c), None)
    if age_col is None or "AGE_AGE-AT-VISIT" not in df.columns:
        return df

    offsets = {"BLSC": 0, "V02": 0.5, "V04": 1, "V05": 1.5, "V06": 2,
               "V07": 2.5, "V08": 3, "V09": 3.5, "V10": 4, "V11": 4.5, "V12": 5}

    age_num = pd.to_numeric(df["AGE_AGE-AT-VISIT"], errors="coerce")
    enroll  = pd.to_numeric(df[age_col], errors="coerce")
    offset  = df["EVENT_ID"].map(offsets).fillna(0)

    # Fill only rows where age is missing and enroll age is known
    fill_mask = age_num.isna() & enroll.notna()
    df.loc[fill_mask, "AGE_AGE-AT-VISIT"] = (enroll + offset)[fill_mask]
    return df


def _propagate_saa_to_blsc(df: pd.DataFrame) -> pd.DataFrame:
    """
    Backfill SAA (seed amplification assay for α-synuclein) status to the BLSC row.

    SAA is the primary stratification biomarker for PPMI analyses.  Some patients
    were not tested at baseline but were tested at a later visit.  For baseline
    analyses, we propagate the first definitive result (Positive / Negative) backward
    to BLSC so these patients are not excluded from stratified comparisons.

    Patients who already have a BLSC SAA result are left untouched.
    Also creates SAA_SAA-Status-bin (1 = Positive, 0 = Negative, NaN = missing).
    """
    if "SAA_SAA-Status" not in df.columns:
        return df
    saa_col = "SAA_SAA-Status"
    df = df.copy()

    # For patients whose BLSC SAA is already set, leave alone
    blsc_mask   = df["EVENT_ID"] == "BLSC"
    has_blsc_saa = df.loc[blsc_mask].groupby("PATNO")[saa_col].transform(
        lambda x: x.isin(["Positive", "Negative"]).any()
    )
    patnos_missing = df.loc[blsc_mask & ~has_blsc_saa.reindex(df.index, fill_value=True), "PATNO"].unique()

    # Among non-BLSC visits for those patients, find first definitive result
    non_blsc = df[~blsc_mask & df["PATNO"].isin(patnos_missing) & df[saa_col].isin(["Positive", "Negative"])]
    first_result = non_blsc.sort_values("EVENT_ID").groupby("PATNO")[saa_col].first()

    for patno, status in first_result.items():
        df.loc[(df["PATNO"] == patno) & blsc_mask, saa_col] = status

    df["SAA_SAA-Status-bin"] = df[saa_col].map({"Positive": 1, "Negative": 0})
    return df


def _raw(name: str) -> Path:
    return paths.raw_file(name)


def step1_load_and_merge() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the 12 raw files and outer-merge them into a visit-level and a participant-level table."""
    print("\n── STEP 1: load & merge raw CSVs ──")
    age_file = TIMEPOINT_SOURCES[0][0]
    tp_df = pd.read_csv(_raw(age_file), low_memory=False)
    tp_df = tp_df.drop_duplicates(subset=["PATNO", "EVENT_ID"], keep="first")
    tp_df.columns = [f"AGE_{c}" if c not in ("PATNO", "EVENT_ID") else c for c in tp_df.columns]
    for name, prefix, is_saa in TIMEPOINT_SOURCES[1:]:
        df = _load_prefix(_raw(name), prefix, is_saa=is_saa)
        if df.duplicated(subset=["PATNO", "EVENT_ID"]).any():
            df = df.drop_duplicates(subset=["PATNO", "EVENT_ID"], keep="first")
        tp_df = pd.merge(tp_df, df, on=["PATNO", "EVENT_ID"], how="outer")
    tp_df.columns = [replace_underscores(c) for c in tp_df.columns]
    print(f"  Longitudinal shape: {tp_df.shape}")

    cs_df = _load_prefix(_raw(CROSS_SECTIONAL_SOURCES[0][0]), "DEMO")
    for name, prefix in CROSS_SECTIONAL_SOURCES[1:]:
        df = pd.read_csv(_raw(name), low_memory=False)
        if "EVENT_ID" not in df.columns:
            df["EVENT_ID"] = "BL"
        df = df.drop_duplicates(subset=["PATNO", "EVENT_ID"], keep="first")
        df.columns = [f"{prefix}_{c}" if c not in ("PATNO", "EVENT_ID") else c for c in df.columns]
        cs_df = pd.merge(cs_df, df, on=["PATNO", "EVENT_ID"], how="outer")
    cs_df["dataset"] = "PPMI"
    tp_df["dataset"] = "PPMI"
    cs_df.columns = [replace_underscores(c) for c in cs_df.columns]
    print(f"  Cross-sectional shape: {cs_df.shape}")
    return tp_df, cs_df


def step2_harmonize(longitudinal: pd.DataFrame, cs_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Consolidate screening/baseline visits, compute age at diagnosis, keep one UPDRS-III per
    visit by medication state and bucket visits."""
    print("\n── STEP 2: visit harmonization ──")
    blsc = _compute_blsc(cs_df)
    blsc = _get_age_at_diagnosis(blsc)
    longitudinal = longitudinal.dropna(subset=["EVENT_ID"])
    valid_tps = [tp for tp in longitudinal["EVENT_ID"].unique()
                 if str(tp).startswith("V") or tp in ("BL", "SC")]
    longitudinal = longitudinal[longitudinal["EVENT_ID"].isin(valid_tps)]
    if "UPDRS-III_PDSTATE" in longitudinal.columns:
        longitudinal = _split_updrs3_by_state(longitudinal)
    processed = _group_by_year(longitudinal, YEARLY_DICT)
    print(f"  Harmonised longitudinal shape: {processed.shape}")
    return processed, blsc


def step3_derive(longitudinal: pd.DataFrame, cs_df: pd.DataFrame) -> pd.DataFrame:
    """Merge the two tables and derive the variables this study uses."""
    print("\n── STEP 3: merge & derive variables ──")
    updrs_np_cols = [c for c in longitudinal.columns if "UPDRS" in c and "_NP" in c]
    longitudinal[updrs_np_cols] = longitudinal[updrs_np_cols].replace(101, np.nan)
    long_for_merge = longitudinal.drop(columns=["dataset", "COMPUTE_AGEDIAG"], errors="ignore")
    cs_no_event = cs_df.drop(columns=["EVENT_ID"], errors="ignore")
    merged = pd.merge(cs_no_event, long_for_merge, on="PATNO", how="inner")
    merged = _impute_age_from_enroll(merged)
    merged["HYPOSMIA"] = _compute_hyposmia_vectorised(merged)
    merged = _propagate_saa_to_blsc(merged)
    print(f"  Final shape: {merged.shape}")
    return merged


def check_raw_files() -> None:
    """Warn (do not stop) when a raw file differs from the release the paper used."""
    import hashlib
    listed = (paths.REPO / "expected" / "ppmi_raw_files.sha256").read_text().splitlines()
    differ = []
    for line in listed:
        if not line.strip() or line.startswith("#"):
            continue
        digest, name = line.split(maxsplit=1)
        p = _raw(name.replace("_{date}.csv", ""))
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            differ.append(p.name)
    if differ:
        print("WARNING: these files differ from the PPMI release used for the paper; results will "
              "not match exactly:\n  " + "\n  ".join(differ), file=sys.stderr)
    else:
        print("all 12 raw files match the release used for the paper")


def main() -> None:
    print(f"raw PPMI files: {paths.RAW_DIR}")
    check_raw_files()
    tp, cs = step1_load_and_merge()
    tp2, cs2 = step2_harmonize(tp, cs)
    merged = step3_derive(tp2, cs2)
    paths.CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(paths.CHECKPOINT, index=False)
    print(f"\nwrote {paths.CHECKPOINT}  ({merged['PATNO'].nunique()} participants, {len(merged)} rows)")


if __name__ == "__main__":
    main()
