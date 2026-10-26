"""Combine the genetic-algorithm fronts of all seeds into the best panel per length.

Reads every pareto_saa_c3_seed<seed>.csv in --results-dir (genetic_algorithm.py) and
writes summary_saa_c3.csv there: the best panel per length, with its C3 Validation / C1 /
C2 metrics.

Panel ranking: the --select-on metric first (Discovery balanced accuracy), then the number
of seeds that found the same item set. The evaluation sets (C3 Validation, C1, C2) are
reported but never used to choose a panel.

run_all.sh step 4:
    python src/aggregate_ga_results.py --results-dir OUTPUT_DIR/results --select-on train_bacc_macro
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd

import paths  # noqa: E402
from odour_names import NAMES  # noqa: E402

RESULTS_DIR = paths.RESULTS

def load_scent_names() -> dict[str, str]:
    return {f"{i:02d}": n for i, n in NAMES.items()}


def load_fronts(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no front files matched {pattern}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print(f"loaded {len(df)} panels from {len(files)} seeds")
    return df


def add_recurrence(df: pd.DataFrame) -> pd.DataFrame:
    """How many distinct seeds selected each exact item set."""
    rec = df.groupby("items")["seed"].nunique().rename("n_seeds")
    return df.merge(rec, on="items", how="left")


def best_per_size(df: pd.DataFrame, sel: str) -> pd.DataFrame:
    ranked = df.sort_values([sel, "n_seeds", "train_bacc_macro"],
                            ascending=[False, False, False])
    return ranked.groupby("n_items", as_index=False).head(1).sort_values("n_items")


def main() -> None:
    global RESULTS_DIR
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default=str(RESULTS_DIR),
                    help="folder holding the pareto fronts; outputs are written here too")
    # Selecting on a Validation column would choose each length's winner on evaluation data.
    ap.add_argument("--select-on", default="train_bacc_macro",
                    help="metric used to pick the best panel per length (default: Discovery balanced accuracy)")
    args = ap.parse_args()

    RESULTS_DIR = Path(args.results_dir)
    pattern = str(RESULTS_DIR / "pareto_saa_c3_seed*[0-9].csv")
    print(f"pattern: {pattern}")

    names = load_scent_names()
    df = add_recurrence(load_fronts(pattern))
    if args.select_on not in df.columns:
        raise SystemExit(f"--select-on {args.select_on} not in front columns")

    best = best_per_size(df, args.select_on)
    cols = ["n_items", "items", "n_seeds", "cutoff_male", "cutoff_female",
            "train_bacc_macro", "c3_test_bacc_macro", "c3_test_sens_macro",
            "c3_test_spec_macro", "c1_pd_bacc_macro", "c1_pd_sens_macro",
            "c1_pd_spec_macro", "c2_irbd_bacc_macro", "c2_irbd_sens_macro",
            "c2_irbd_spec_macro"]
    cols = [c for c in cols if c in best.columns]
    best_out = best[cols].copy()
    if names:
        best_out["scents"] = [", ".join(names.get(i, i) for i in str(s).split())
                              for s in best_out["items"]]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    best_out.to_csv(RESULTS_DIR / "summary_saa_c3.csv", index=False)

    print(f"\n=== best panel per length (selected on {args.select_on}; C1/C2 reported only) ===")
    show = [c for c in ["n_items", "n_seeds", "train_bacc_macro", "c3_test_bacc_macro",
                        "c1_pd_bacc_macro", "c2_irbd_bacc_macro"] if c in best_out.columns]
    print(best_out[show].to_string(index=False))
    print(f"\nwrote {RESULTS_DIR}/summary_saa_c3.csv")


if __name__ == "__main__":
    main()
