"""Summarise the repeated-split replicates: length-vs-performance bands and odour stability.

Reads results/repeated_splits/split*.csv (repeated_splits.py) and writes

    results/repeated_splits_curve.csv       per length: median, IQR, 95% band
    results/repeated_splits_odorants.csv    per odour: selection frequency

These are the data behind Figure 2. run_all.sh (step 5) runs

    python summarise_repeated_splits.py --stability-range 8-10

Reading the curve
-----------------
Each replicate contributes one winner per panel length, chosen on TRAINING balanced
accuracy within that replicate's own Discovery set, then evaluated on that
replicate's held-out Validation set. So the band is a distribution over
partitions, not over GA restarts: it shows how much the curve would have moved
if different people had been in Discovery.

C1 and C2 are the same participants in every replicate (they are never split), so
their bands reflect only which odour set won, not sampling of the evaluation cohort.
They show whether external performance depends on the particular odours that won.

Reading the stability table
---------------------------
Selection frequency is the proportion of winning panels of the given lengths that
contain the odour. An odour appearing in most replicates is robustly chosen; one
appearing in a minority is interchangeable with others of similar information content.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from odour_names import NAMES  # noqa: E402

RESULTS = paths.RESULTS
SPLITS = RESULTS / "repeated_splits"

ARMS = [("val", "C3 validation set"), ("c1_pd", "C1 PD"), ("c2_irbd", "C2 iRBD")]


def load_scent_names() -> dict[str, str]:
    return {f"{i:02d}": n for i, n in NAMES.items()}


def load_replicates(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no replicate files matched {pattern}\n"
                         "run repeated_splits.py first")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print(f"loaded {len(df)} winners from {len(files)} replicate files "
          f"({df['split'].nunique()} splits x {df['seed'].nunique()} seeds)")
    return df


def curve(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, g in df.groupby("n_items"):
        rec = {"n_items": int(k), "n_replicates": len(g)}
        for arm, _lab in ARMS:
            col = f"{arm}_bacc_macro"
            if col not in g:
                continue
            v = pd.to_numeric(g[col], errors="coerce").dropna().to_numpy()
            if not len(v):
                continue
            rec[f"{arm}_median"] = np.median(v)
            rec[f"{arm}_q25"] = np.percentile(v, 25)
            rec[f"{arm}_q75"] = np.percentile(v, 75)
            rec[f"{arm}_p2.5"] = np.percentile(v, 2.5)
            rec[f"{arm}_p97.5"] = np.percentile(v, 97.5)
            rec[f"{arm}_min"] = v.min()
            rec[f"{arm}_max"] = v.max()
        tr = pd.to_numeric(g["train_bacc_macro"], errors="coerce").dropna()
        rec["train_median"] = float(np.median(tr)) if len(tr) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("n_items")


def odorant_frequency(df: pd.DataFrame, names: dict[str, str],
                      lo: int, hi: int) -> pd.DataFrame:
    sub = df[(df.n_items >= lo) & (df.n_items <= hi)]
    n = len(sub)
    if n == 0:
        raise SystemExit(f"no winners with {lo}-{hi} items")
    counts: dict[str, int] = {}
    for s in sub["items"]:
        for it in str(s).split():
            counts[it] = counts.get(it, 0) + 1
    rows = [{"item": k, "scent": names.get(k, ""), "n_panels": v,
             "pct_of_panels": round(100 * v / n, 1)} for k, v in counts.items()]
    out = pd.DataFrame(rows).sort_values("n_panels", ascending=False)
    out.attrs["n_panels_total"] = n
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stability-range", default="8-10",
                    help="panel lengths whose winners are counted for odour selection frequency")
    args = ap.parse_args()

    lo, hi = (int(v) for v in args.stability_range.split("-"))
    names = load_scent_names()
    df = load_replicates(str(SPLITS / "split*.csv"))

    cv = curve(df)
    cv.to_csv(RESULTS / "repeated_splits_curve.csv", index=False)
    freq = odorant_frequency(df, names, lo, hi)
    freq.to_csv(RESULTS / "repeated_splits_odorants.csv", index=False)

    print("\n=== length vs balanced accuracy, median [IQR] (95% band) across splits ===")
    hdr = f"{'items':>5s} {'reps':>5s} " + " ".join(f"{lab:>34s}" for _a, lab in ARMS)
    print(hdr)
    for _, r in cv.iterrows():
        cells = []
        for arm, _lab in ARMS:
            if f"{arm}_median" not in r or r[f"{arm}_median"] != r[f"{arm}_median"]:
                cells.append(f"{'—':>34s}")
                continue
            cells.append(f"{r[f'{arm}_median']:.3f} [{r[f'{arm}_q25']:.3f}-"
                         f"{r[f'{arm}_q75']:.3f}] ({r[f'{arm}_p2.5']:.3f}-"
                         f"{r[f'{arm}_p97.5']:.3f})".rjust(34))
        print(f"{int(r.n_items):>5d} {int(r.n_replicates):>5d} " + " ".join(cells))

    print(f"\n=== odorant selection frequency, {lo}-{hi}-item winners "
          f"(n={freq.attrs['n_panels_total']} panels) ===")
    print(freq.to_string(index=False))
    robust = freq[freq.pct_of_panels >= 75]
    swap = freq[(freq.pct_of_panels >= 20) & (freq.pct_of_panels < 50)]
    print(f"\nselected in >=75% of replicates ({len(robust)}): "
          f"{', '.join(f'{r.scent or r.item}' for r in robust.itertuples())}")
    print(f"selected in 20-50% ({len(swap)}, effectively interchangeable): "
          f"{', '.join(f'{r.scent or r.item}' for r in swap.itertuples())}")

    print(f"\nwrote {RESULTS/'repeated_splits_curve.csv'}")
    print(f"wrote {RESULTS/'repeated_splits_odorants.csv'}")


if __name__ == "__main__":
    main()
