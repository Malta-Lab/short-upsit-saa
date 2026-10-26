"""Baseline tests evaluated the same way as the genetic-algorithm panels.

Two baselines for detecting SAA positivity:
  1. Full UPSIT  (40 items, sex-specific sum cut-off)
  2. Age + sex   (logistic regression, no olfactory items)

Each is fitted on the C3 Discovery set (class-balanced) and applied unchanged to C3
Validation, C1 (PD) and C2 (iRBD), exactly as the panels are.

Input: the analysis datasets in OUTPUT_DIR/data.
Output: OUTPUT_DIR/results/comparators.csv, one row per baseline, evaluation set and
split (discovery/validation), in the same metric columns as the panel results.

run_all.sh step 4:
    python src/evaluate_comparators.py
"""

import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, confusion_matrix

from data_access import load_data  # noqa: E402
import paths  # noqa: E402


SAA_TARGET = "SAA_SAA-Status-bin"
SEX_COL    = "DEMO_SEX"
AGE_COL    = "AGE_AGE-AT-VISIT"


# ── helpers ──────────────────────────────────────────────────────────────────

def _male_mask(sex_vec) -> np.ndarray:
    arr = np.asarray(sex_vec)
    if np.issubdtype(arr.dtype, np.number):
        return arr == 1
    vals = pd.Series(arr).astype(str).str.upper().str.strip()
    return vals.isin(["1", "M", "MALE"]).to_numpy()


def _metrics_for_group(y, pred, mask):
    if mask.sum() == 0:
        return np.nan, np.nan, np.nan
    ys, ps = y[mask], pred[mask]
    bacc = balanced_accuracy_score(ys, ps)
    sens = recall_score(ys, ps, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(ys, ps, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return bacc, sens, spec


def _sex_macro(y, pred, male_mask):
    bM, snsM, spcM = _metrics_for_group(y, pred, male_mask)
    bF, snsF, spcF = _metrics_for_group(y, pred, ~male_mask)
    return {
        "bacc_macro":  float(np.nanmean([bM, bF])),
        "bacc_male":   float(bM) if not np.isnan(bM) else None,
        "bacc_female": float(bF) if not np.isnan(bF) else None,
        "sensitivity_macro":  float(np.nanmean([snsM, snsF])),
        "sensitivity_male":   float(snsM) if not np.isnan(snsM) else None,
        "sensitivity_female": float(snsF) if not np.isnan(snsF) else None,
        "specificity_macro":  float(np.nanmean([spcM, spcF])),
        "specificity_male":   float(spcM) if not np.isnan(spcM) else None,
        "specificity_female": float(spcF) if not np.isnan(spcF) else None,
    }


def _best_cutoff(X_sum, y, male_mask):
    n_items = int(X_sum.max()) + 1
    best_M = best_F = -1.0
    cut_M = cut_F = 0
    for c in range(n_items + 1):
        pred = (X_sum <= c).astype(int)
        if male_mask.any():
            b = balanced_accuracy_score(y[male_mask], pred[male_mask])
            if b > best_M:
                best_M, cut_M = b, c
        if (~male_mask).any():
            b = balanced_accuracy_score(y[~male_mask], pred[~male_mask])
            if b > best_F:
                best_F, cut_F = b, c
    return cut_M, cut_F


def _apply_cutoffs(X_sum, male_mask, cut_M, cut_F):
    pred = np.zeros(len(X_sum), dtype=int)
    pred[male_mask]  = (X_sum[male_mask]  <= cut_M).astype(int)
    pred[~male_mask] = (X_sum[~male_mask] <= cut_F).astype(int)
    return pred


def _get_upsit_cols(df):
    return [c for c in df.columns if c.startswith("UPSIT_SCENT-") and c.endswith("-CORRECT")]


def _complete(X_train, X_val):
    """The analysis datasets are already imputed (build_datasets.py); stop if an item is missing."""
    if X_train.isna().any().any() or X_val.isna().any().any():
        raise SystemExit("missing UPSIT items: run build_datasets.py first")
    return X_train, X_val


def _base_row(model_name, model_type, task, split, dataset, features, num_features,
              cut_M, cut_F):
    return {
        "model_name":    model_name,
        "model_type":    model_type,
        "task":          task,
        "split":         split,
        "dataset":       dataset,
        "features":      features,
        "num_features":  num_features,
        "cutoff_male":   cut_M,
        "cutoff_female": cut_F,
    }


# ── evaluation functions ──────────────────────────────────────────────────────

def eval_sum_baseline(name, model_type, task, disc_df, val_df, target, feat_cols):
    """Evaluate the 40-item sum-threshold comparator."""
    rows = []

    disc_df = disc_df.dropna(subset=[target, SEX_COL])
    val_df  = val_df.dropna(subset=[target, SEX_COL])

    available = [c for c in feat_cols if c in disc_df.columns and c in val_df.columns]
    if not available:
        print(f"  [WARN] {name}/{task}: no feature columns found, skipping")
        return rows

    Xd = disc_df[available].apply(pd.to_numeric, errors="coerce")
    Xv = val_df[available].apply(pd.to_numeric, errors="coerce")
    Xd, Xv = _complete(Xd, Xv)

    yd = disc_df[target].astype(float).astype(int).values
    yv = val_df[target].astype(float).astype(int).values
    male_d = _male_mask(disc_df[SEX_COL].values)
    male_v = _male_mask(val_df[SEX_COL].values)

    sum_d = Xd.sum(axis=1).values
    sum_v = Xv.sum(axis=1).values

    cut_M, cut_F = _best_cutoff(sum_d, yd, male_d)

    for split, y, X_sum, male_mask, ds_name in [
        ("discovery",  yd, sum_d, male_d, "disc"),
        ("validation", yv, sum_v, male_v, "val"),
    ]:
        pred = _apply_cutoffs(X_sum, male_mask, cut_M, cut_F)
        base = _base_row(name, model_type, task, split, ds_name,
                         ",".join(available), len(available), cut_M, cut_F)
        rows.append({**base, **_sex_macro(y, pred, male_mask)})

    return rows


def eval_age_sex_baseline(task, disc_df, val_df, target):
    """Logistic regression on age + sex only. No olfactory features."""
    rows = []
    FEATURES = [AGE_COL, SEX_COL]

    disc_df = disc_df.dropna(subset=[target, AGE_COL, SEX_COL]).copy()
    val_df  = val_df.dropna(subset=[target, AGE_COL, SEX_COL]).copy()

    for df in [disc_df, val_df]:
        df[AGE_COL] = pd.to_numeric(df[AGE_COL], errors="coerce")
        df[SEX_COL] = pd.to_numeric(df[SEX_COL], errors="coerce")

    disc_df = disc_df.dropna(subset=FEATURES)
    val_df  = val_df.dropna(subset=FEATURES)

    Xd = disc_df[FEATURES].values
    Xv = val_df[FEATURES].values
    yd = disc_df[target].astype(float).astype(int).values
    yv = val_df[target].astype(float).astype(int).values
    male_d = _male_mask(disc_df[SEX_COL].values)
    male_v = _male_mask(val_df[SEX_COL].values)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(Xd, yd)

    for split, X, y, male_mask, ds_name in [
        ("discovery",  Xd, yd, male_d, "disc"),
        ("validation", Xv, yv, male_v, "val"),
    ]:
        pred = clf.predict(X)
        base = _base_row("age_sex_lr", "logistic_regression", task, split, ds_name,
                         ",".join(FEATURES), len(FEATURES), None, None)
        rows.append({**base, **_sex_macro(y, pred, male_mask)})

    return rows


# ── main ─────────────────────────────────────────────────────────────────────

def run_c123(outdir: Path) -> None:
    """Fit every baseline on C3 Discovery and evaluate it in each evaluation set."""
    print("Loading datasets ...")
    c3_train = load_data("c3_develop_train")
    arms = [
        ("c3_internal", load_data("c3_develop_test")),
        ("c1_pd",       load_data("c1_pd_eval")),
        ("c2_irbd",     load_data("c2_irbd_eval")),
    ]

    upsit_cols = _get_upsit_cols(c3_train)
    print(f"UPSIT columns found: {len(upsit_cols)}")

    rows = []
    for task, test_df in arms:
        n_pos = int((test_df[SAA_TARGET] == 1).sum())
        n_neg = int((test_df[SAA_TARGET] == 0).sum())
        print(f"\n--- {task}: n={len(test_df)} ({n_pos} SAA+ / {n_neg} SAA-) ---")
        if min(n_pos, n_neg) < 30:
            print(f"  [WARN] smallest class is {min(n_pos, n_neg)} — treat as exploratory")
        rows += eval_sum_baseline("full_upsit", "sum_threshold", task,
                                  c3_train, test_df, SAA_TARGET, upsit_cols)
        rows += eval_age_sex_baseline(task, c3_train, test_df, SAA_TARGET)

    out = pd.DataFrame(rows)
    out_path = outdir / "comparators.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved {len(out)} rows to {out_path}")
    show = [c for c in ["model_name", "task", "num_features", "bacc_macro",
                        "sensitivity_macro", "specificity_macro"] if c in out.columns]
    print(out[show].to_string(index=False))


def main():
    ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    outdir = paths.RESULTS
    outdir.mkdir(parents=True, exist_ok=True)
    run_c123(outdir)


if __name__ == "__main__":
    main()
