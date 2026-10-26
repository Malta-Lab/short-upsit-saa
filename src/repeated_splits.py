"""Repeated stratified splits of C3: does the selected odour set depend on the partition?

The ten GA seeds of the main analysis vary only the starting population; they all search
the same Discovery set of C3, so they say nothing about sensitivity to which people were
in Discovery. This script re-splits C3 many times, re-runs the GA on each Discovery set,
and evaluates the per-length winners on the matching Validation set and on C1 and C2
(which are never split and are therefore comparable across replicates).

Design
------
Each replicate re-splits the full C3 eligible set (n=1,117) 60/40, stratified as in the
main analysis (SAA status x sex x age band x UPSIT administration mode). The Discovery
set is then class-balanced on SAA x sex x age band exactly as build_datasets.py
does, the GA runs with `--seeds-per-split` seeds (41, 42, ...), and for each panel length
the winner is the panel with the highest TRAINING balanced accuracy. Selecting on training
rather than on the Validation set is deliberate: the Validation set is what is being
measured, so choosing on it would reintroduce the selection optimism this analysis
quantifies.

run_all.sh (step 5) runs 30 splits x 2 seeds with the main GA's settings:

    python repeated_splits.py --n-splits 30 --seeds-per-split 2 --jobs $JOBS \
        --overwrite --pop-size 1000 --n-gen 80 --patience 20 --max-features 40 \
        --validation-fraction 0.4 --split-seed-base 1000 --balance-seed 42

Output: results/repeated_splits/split<NNN>_seed<S>.csv, one file per (split, seed) holding
the winning panel of each length and its metrics. Existing files are skipped unless
`--overwrite` is given, so an interrupted run can be resumed.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths  # noqa: E402

TARGET = "SAA_SAA-Status-bin"
SEX_COL = "DEMO_SEX"
AGE_COL = "AGE_AGE-AT-VISIT"
OUTDIR = paths.RESULTS / "repeated_splits"


def age_bin(age) -> pd.Series:
    return pd.cut(pd.to_numeric(age, errors="coerce"),
                  bins=[-np.inf, 49, 59, 69, 79, np.inf],
                  labels=["<50", "50-59", "60-69", "70-79", "80+"])


def load_c3_all() -> pd.DataFrame:
    """The full C3 eligible set (n=1,117) = the two C3 arms of the main split concatenated.

    These arms are already imputed, with donors from the main Discovery split, so for the
    few controls with 1-2 imputed items a replicate's held-out set can carry information
    from the main Discovery split. The effect is negligible, but the guarantee that
    imputation donors come only from Discovery holds for the main analysis only."""
    from data_access import load_data
    a = load_data("c3_develop_train_full")
    b = load_data("c3_develop_test")
    df = pd.concat([a, b], ignore_index=True)
    if df["PATNO"].duplicated().any():
        raise SystemExit("duplicate PATNO across the two C3 arms")
    return df


def stratum_labels(df: pd.DataFrame) -> pd.Series:
    """SAA status x sex x age band x UPSIT administration mode."""
    saa = pd.to_numeric(df[TARGET], errors="coerce").astype("Int64").astype(str)
    sex = pd.to_numeric(df[SEX_COL], errors="coerce").astype("Int64").astype(str)
    return (saa + "|" + sex + "|" + age_bin(df[AGE_COL]).astype(str)
            + "|" + df.get("upsit_mode", pd.Series("na", index=df.index)).astype(str))


def split_c3(df: pd.DataFrame, validation_fraction: float, seed: int) -> pd.Series:
    """Stratified 60/40 split, same rule as build_split_registry.assign_splits."""
    strata = stratum_labels(df)
    rng = np.random.default_rng(seed)
    split = pd.Series("discovery", index=df.index)
    for _, idx in strata.groupby(strata, sort=True):
        pat = rng.permutation(idx.index.to_numpy())
        n = len(pat)
        if n == 1:
            k = int(rng.random() < validation_fraction)
        else:
            k = max(1, min(int(round(n * validation_fraction)), n - 1))
        split.loc[pat[:k]] = "validation"
    return split


def balance(rows: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Downsample the majority SAA class within each sex x age-bin stratum."""
    r = rows.copy()
    r["_bin"] = age_bin(r[AGE_COL]).astype(str)
    kept = []
    for _, grp in r.groupby([SEX_COL, "_bin"], dropna=False):
        pos = grp[grp[TARGET] == 1]
        neg = grp[grp[TARGET] == 0]
        n = min(len(pos), len(neg))
        if n:
            kept.append(pos.sample(n=n, random_state=seed))
            kept.append(neg.sample(n=n, random_state=seed))
    if not kept:
        raise RuntimeError("balancing produced an empty discovery set")
    return pd.concat(kept).drop(columns=["_bin"])


def arrays(df: pd.DataFrame, features: list[str]):
    X = df[features].to_numpy(float)
    y = pd.to_numeric(df[TARGET], errors="coerce").astype(int).to_numpy()
    sex = pd.to_numeric(df[SEX_COL], errors="coerce").to_numpy()
    return X, y, sex


def run_one(split_id: int, seed: int, cfg: dict) -> str:
    """One (split, seed) replicate. Runs in a worker process."""
    import genetic_algorithm as T
    from data_access import load_data

    out = OUTDIR / f"split{split_id:03d}_seed{seed}.csv"
    if out.exists() and not cfg["overwrite"]:
        return f"skip  split {split_id} seed {seed} (exists)"

    c3 = load_c3_all()
    features = T.item_columns(c3)
    split = split_c3(c3, cfg["validation_fraction"], cfg["split_seed_base"] + split_id)
    disc_full = c3[split == "discovery"]
    val = c3[split == "validation"]
    disc = balance(disc_full, cfg["balance_seed"])

    Xtr, ytr, sextr = arrays(disc, features)
    if len(np.unique(ytr)) < 2:
        return f"FAIL  split {split_id} seed {seed}: discovery lacks both SAA classes"

    ga_args = SimpleNamespace(seed=seed, pop_size=cfg["pop_size"], n_gen=cfg["n_gen"],
                              patience=cfg["patience"], max_features=cfg["max_features"])
    front = T.run_ga(Xtr, ytr, sextr, features, ga_args)

    eval_sets = {"val": arrays(val, features)}
    for label, key in [("c1_pd", "c1_pd_eval"), ("c2_irbd", "c2_irbd_eval")]:
        eval_sets[label] = arrays(load_data(key), features)

    # winner per length, chosen on TRAINING balanced accuracy (not on `val`)
    best: dict[int, tuple] = {}
    for ind in front:
        idx = [i for i, b in enumerate(ind) if b]
        if not idx:
            continue
        k = len(idx)
        fit = ind.fitness.values[0]
        if k not in best or fit > best[k][0]:
            best[k] = (fit, idx, ind.cut_M, ind.cut_F)

    rows = []
    for k in sorted(best):
        fit, idx, cm, cf = best[k]
        rec = dict(split=split_id, seed=seed, n_items=k,
                   items=" ".join(features[i].split("-")[1] for i in idx),
                   cutoff_male=cm, cutoff_female=cf, train_bacc_macro=fit,
                   n_discovery=len(disc), n_validation=len(val))
        for label, (X, y, sex) in eval_sets.items():
            for mk, mv in T.metrics(X, y, sex, idx, cm, cf).items():
                rec[f"{label}_{mk}"] = mv
        rows.append(rec)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return f"done  split {split_id} seed {seed}: {len(rows)} lengths -> {out.name}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-splits", type=int, default=30)
    ap.add_argument("--seeds-per-split", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=8)
    # Defaults equal the main GA's (genetic_algorithm.py), so each
    # replicate repeats the main analysis on a different partition.
    ap.add_argument("--pop-size", type=int, default=1000)
    ap.add_argument("--n-gen", type=int, default=80)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--max-features", type=int, default=40,
                    help="cap panel length; 40 = no cap, as in the main GA")
    ap.add_argument("--validation-fraction", type=float, default=0.4)
    ap.add_argument("--split-seed-base", type=int, default=1000,
                    help="split i uses seed split_seed_base + i")
    ap.add_argument("--balance-seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = dict(pop_size=args.pop_size, n_gen=args.n_gen, patience=args.patience,
               max_features=args.max_features,
               validation_fraction=args.validation_fraction,
               split_seed_base=args.split_seed_base, balance_seed=args.balance_seed,
               overwrite=args.overwrite)

    tasks = [(s, seed) for s in range(args.n_splits)
             for seed in range(41, 41 + args.seeds_per_split)]
    print(f"{len(tasks)} replicates ({args.n_splits} splits x {args.seeds_per_split} "
          f"seeds), {args.jobs} workers")
    print(f"GA: pop {args.pop_size}, <= {args.n_gen} generations, patience "
          f"{args.patience}, max {args.max_features} items")
    print("stratification: SAA x sex x age band x UPSIT mode\n")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    done = fail = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(run_one, s, seed, cfg): (s, seed) for s, seed in tasks}
        for fut in as_completed(futs):
            s, seed = futs[fut]
            try:
                msg = fut.result()
                print(msg, flush=True)
                done += 1
            except Exception as exc:  # noqa: BLE001
                print(f"ERROR split {s} seed {seed}: {exc!r}", flush=True)
                fail += 1
    print(f"\ncompleted {done}, failed {fail}")
    print(f"files in {OUTDIR}: {len(list(OUTDIR.glob('split*.csv')))}")


if __name__ == "__main__":
    main()
