"""Build the five analysis datasets from the split registry.

Input:  data/split_registry_c123r.csv (build_split_registry.py) and the checkpoint
Output (data/), the 40 UPSIT items plus target and covariates for each participant:
    upsit_c123r_c3_develop_train.csv        C3 Discovery, balanced on SAA x sex x age_bin
                                            (the genetic algorithm's training set)
    upsit_c123r_c3_develop_train_full.csv   C3 Discovery, unbalanced (sensitivity)
    upsit_c123r_c3_develop_test.csv         C3 Validation, natural class distribution
    upsit_c123r_c1_pd_eval.csv              C1 PD in full -- external evaluation
    upsit_c123r_c2_irbd_eval.csv            C2 iRBD in full -- external evaluation
    generated_dataset_c123r_summary.csv     counts per dataset

Balancing
---------
The C3 training set is balanced on SAA status x sex x age_bin: SAA-positive
participants are older on average and UPSIT is age-sensitive, so an unbalanced
training set lets the model learn age rather than olfaction. Only the training set is
balanced; the C3 Validation set keeps its natural class distribution, and balanced
accuracy, the reported metric, handles the class imbalance. The unbalanced training
set is written alongside so the choice can be checked.

Hyposmia
--------
`hyposmia` is PPMI's own UPSIT percentile (UPSIT_UPSIT-PRCNTGE, Brumm norms) <= 15th,
the definition the manuscript uses for the 40-item comparator.

Item missingness
----------------
Up to 2 missing items are imputed from the 5 nearest complete participants of the
Discovery split (knn_impute_from_donors), so no Validation, C1 or C2 participant
contributes to anyone's imputed values. No participant in this release is missing more
than 2 items. PPMI's own UPSIT_TOTAL-CORRECT already scores missing scents as correct
for these participants (flagged UPSIT_IMPUTED-DATA), so their totals sit 1-2 points high.

run_all.sh step 2:   python build_datasets.py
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
import define_cohorts as dc  # noqa: E402

from build_split_registry import (  # noqa: E402
    AGE_COL,
    CHECKPOINT,
    DATASET_COL,
    SAA_STATUS_COL,
    SEX_COL,
    UPSIT_CORRECT_COLUMNS,
    UPSIT_FORM_COL,
    UPSIT_IMPUTED_COL,
    UPSIT_TOTAL_COL,
    add_age_bin,
)

REGISTRY_PATH = DATA_DIR / "split_registry_c123r.csv"
PCT_COL = "UPSIT_UPSIT-PRCNTGE"   # PPMI's own age/sex percentile (Brumm norms, same UPSIT row)
SUMMARY_PATH = DATA_DIR / "generated_dataset_c123r_summary.csv"

# Carried into every arm: features, target, covariates, and the columns needed for
# stratified sensitivity analyses and the full-UPSIT baseline.
META_COLUMNS = [
    "cohort", SAA_STATUS_COL, SEX_COL, AGE_COL, UPSIT_TOTAL_COL,
    "hyposmia", "rbdsq", "upsit_mode", "n_missing_items",
    UPSIT_FORM_COL, UPSIT_IMPUTED_COL, "cohortdef", "enrlhpsm", "is_pd",
    "upsit_percentile",
]

OUTPUT_FILES = {
    "c3_develop_train":       "upsit_c123r_c3_develop_train.csv",
    "c3_develop_train_full":  "upsit_c123r_c3_develop_train_full.csv",
    "c3_develop_test":        "upsit_c123r_c3_develop_test.csv",
    "c1_pd_eval":             "upsit_c123r_c1_pd_eval.csv",
    "c2_irbd_eval":           "upsit_c123r_c2_irbd_eval.csv",
}


def load_items(checkpoint: Path) -> pd.DataFrame:
    """Item matrix at each in-person PPMI participant's earliest visit with a UPSIT."""
    cols = (["PATNO", "EVENT_ID", DATASET_COL, SEX_COL, AGE_COL, UPSIT_TOTAL_COL, PCT_COL]
            + UPSIT_CORRECT_COLUMNS)
    df = pd.read_csv(checkpoint, usecols=cols, low_memory=False)
    df = df[df[DATASET_COL].eq("PPMI") & df[UPSIT_TOTAL_COL].notna()]
    df["_rank"] = dc.visit_rank(df["EVENT_ID"])
    df = df.sort_values(["PATNO", "_rank"], kind="mergesort")
    return df.groupby("PATNO", sort=True).head(1).set_index("PATNO")


def knn_impute_from_donors(rows: pd.DataFrame, donors: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Impute missing UPSIT items from the k nearest COMPLETE donor rows — deterministically.

    Each missing item is the mean of the k nearest donors on the observed items, rounded
    to 0/1. The donor pool is supplied explicitly, so evaluation cohorts can be imputed
    from the training data alone. Distances are computed exactly (squared differences of
    0/1 items, i.e. integer mismatch counts) and ties are broken by donor PATNO. Binary
    items produce many exact ties, and a library neighbour search (e.g. scikit-learn)
    can break ties differently with the number of threads; this version gives
    identical output whatever the machine or thread count.
    """
    out = rows.copy()
    pool = donors.loc[donors[UPSIT_CORRECT_COLUMNS].notna().all(axis=1), UPSIT_CORRECT_COLUMNS].astype(float)
    if pool.empty:
        raise SystemExit("no complete donor rows for imputation")
    pool = pool.sort_index(kind="mergesort")          # tie-break order = donor PATNO
    P = pool.to_numpy()
    col = {c: j for j, c in enumerate(UPSIT_CORRECT_COLUMNS)}
    kk = min(k, len(pool))
    for idx, row in out.loc[out[UPSIT_CORRECT_COLUMNS].isna().any(axis=1), UPSIT_CORRECT_COLUMNS].iterrows():
        obs = [col[c] for c in row.index[row.notna()]]
        mis = [col[c] for c in row.index[row.isna()]]
        x = row.to_numpy(dtype=float)[obs]
        dist = ((P[:, obs] - x) ** 2).sum(axis=1)
        nearest = np.argsort(dist, kind="stable")[:kk]
        fill = np.rint(P[nearest][:, mis].mean(axis=0)).astype(int)
        for j, v in zip(mis, fill):
            out.at[idx, UPSIT_CORRECT_COLUMNS[j]] = v
    return out


def assemble_primary(registry: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Panel-eligible registry rows joined to their items; hyposmia relabelled; items imputed."""
    reg = registry[registry["eligible_panel"]].set_index("PATNO")
    # The registry uses the cohort-script names; emit the column names the trainers
    # and evaluate_comparators.py expect.
    reg = reg.rename(columns={"saa_bin": SAA_STATUS_COL, "upsit": UPSIT_TOTAL_COL})
    out = reg.join(items[UPSIT_CORRECT_COLUMNS + [PCT_COL]], how="inner")
    missing = len(reg) - len(out)
    if missing:
        raise SystemExit(f"{missing} eligible participants have no baseline item row")
    out["is_pd"] = out["cohort"].eq("C1_PD").astype(int)
    # The 40-item comparator and the "hyposmic" label use PPMI's own percentile
    # (<= 15th), as the manuscript states.
    out["upsit_percentile"] = pd.to_numeric(out[PCT_COL], errors="coerce")
    if out["upsit_percentile"].isna().any():
        raise SystemExit("PPMI percentile missing for some participants")
    out["hyposmia"] = (out["upsit_percentile"] <= 15).astype(int)
    # Donors from the Discovery split only, so no evaluation participant (C3
    # Validation, C1, C2) contributes information to anyone's imputed values.
    out = knn_impute_from_donors(out, out[out["split"].eq("discovery")])
    if out[UPSIT_CORRECT_COLUMNS].isna().any().any():
        raise SystemExit("imputation left missing item values")
    return out


def balance_saa_sex_age(rows: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Downsample the majority SAA class within each sex x age_bin stratum."""
    rows = rows.copy()
    rows["_age_bin"] = add_age_bin(rows[AGE_COL]).astype(str)
    kept = []
    for (_sex, _bin), grp in rows.groupby([SEX_COL, "_age_bin"], dropna=False):
        pos = grp[grp[SAA_STATUS_COL].eq(1)]
        neg = grp[grp[SAA_STATUS_COL].eq(0)]
        n = min(len(pos), len(neg))
        if n == 0:
            continue  # stratum has only one class -- contributes no contrast
        kept.append(pos.sample(n=n, random_state=seed))
        kept.append(neg.sample(n=n, random_state=seed))
    if not kept:
        raise SystemExit("balancing produced an empty set")
    return pd.concat(kept).drop(columns=["_age_bin"])


def describe(name: str, d: pd.DataFrame) -> dict:
    return {
        "dataset": name, "n": len(d),
        "saa_pos": int((d.get(SAA_STATUS_COL, pd.Series(dtype=float)) == 1).sum()),
        "saa_neg": int((d.get(SAA_STATUS_COL, pd.Series(dtype=float)) == 0).sum()),
        "pd": int((d.get("is_pd", pd.Series(dtype=float)) == 1).sum()),
        "pct_female": round(100 * float((d[SEX_COL] == 0).mean()), 1) if len(d) else np.nan,
        "age_mean": round(float(d[AGE_COL].mean()), 1) if d[AGE_COL].notna().any() else np.nan,
        "upsit_mean": round(float(d[UPSIT_TOTAL_COL].mean()), 2),
        "clinic_upsit": int((d.get("upsit_mode", pd.Series(dtype=object)) == "Clinical Site").sum()),
        "remote_upsit": int((d.get("upsit_mode", pd.Series(dtype=object)) == "Remote").sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--registry", default=str(REGISTRY_PATH))
    ap.add_argument("--checkpoint", default=str(CHECKPOINT))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    registry = pd.read_csv(args.registry, low_memory=False)
    items = load_items(Path(args.checkpoint))
    primary = assemble_primary(registry, items)
    print(f"assembled {len(primary)} panel-eligible participants with complete item vectors")

    feat = UPSIT_CORRECT_COLUMNS
    meta = [c for c in META_COLUMNS if c in primary.columns]

    dev_tr = primary[primary["split"].eq("discovery")]
    dev_te = primary[primary["split"].eq("validation")]
    datasets = {
        "c3_develop_train":      balance_saa_sex_age(dev_tr, args.seed)[feat + meta],
        "c3_develop_train_full": dev_tr[feat + meta],
        "c3_develop_test":       dev_te[feat + meta],
        "c1_pd_eval":            primary[primary["cohort"].eq("C1_PD")][feat + meta],
        "c2_irbd_eval":          primary[primary["cohort"].eq("C2_iRBD")][feat + meta],
    }

    # Leakage guards before anything is written.
    tr_ids = set(datasets["c3_develop_train_full"].index)
    for name in ["c3_develop_test", "c1_pd_eval", "c2_irbd_eval"]:
        overlap = tr_ids & set(datasets[name].index)
        assert not overlap, f"{len(overlap)} training PATNOs leaked into {name}"
    assert set(datasets["c3_develop_train"].index) <= tr_ids, "balanced train not a subset of train"

    rows = []
    for name, d in datasets.items():
        path = DATA_DIR / OUTPUT_FILES[name]
        d.reset_index().to_csv(path, index=False)
        rows.append(describe(name, d))
        print(f"  wrote {path.name:38s} n={len(d)}")

    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_PATH, index=False)
    print("\n" + summary.to_string(index=False))
    print(f"\nwrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
