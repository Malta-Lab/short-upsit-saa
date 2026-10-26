"""Does the class balancing of C3 Discovery drive the reported cut-offs?

The panels in results/summary_saa_c3.csv were selected by the GA on
`upsit_c123r_c3_develop_train` -- the C3 Discovery set downsampled to balance SAA
status within sex x age-bin cells. This script keeps those item sets FIXED and re-fits
only the sex-specific cut-offs on the UNBALANCED C3 Discovery set
(`upsit_c123r_c3_develop_train_full`, n=671), then compares the balanced accuracy of
both cut-off sets on C3 Validation. The 40-item total with fitted cut-offs is included.
C1 and C2 are not evaluated: with the items fixed, their metrics depend only on the
cut-offs.

It does NOT answer whether the GA would have selected different items on the
unbalanced set: the item sets are those chosen on the balanced set.

Re-fitting on the BALANCED set must reproduce `cutoff_male` / `cutoff_female` in
summary_saa_c3.csv exactly, since those came from the same best_cutoffs() call inside
the GA; the script stops if it does not.

Input: OUTPUT_DIR/results/summary_saa_c3.csv and the analysis datasets in OUTPUT_DIR/data.
Output: OUTPUT_DIR/results/c3_balancing_sensitivity.csv, one row per test.

run_all.sh step 4:
    python src/balancing_sensitivity.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from genetic_algorithm import best_cutoffs, load_arm, metrics  # noqa: E402
import paths  # noqa: E402

RESULTS_DIR = paths.RESULTS
ITEMS = [f"UPSIT_SCENT-{i:02d}-CORRECT" for i in range(1, 41)]
FIT_ARMS = {
    "balanced": "c3_develop_train",         # what the GA used
    "unbalanced": "c3_develop_train_full",  # the sensitivity analysis
}
EVAL_ARM = "c3_develop_test"


def main() -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    panels = pd.read_csv(RESULTS_DIR / "summary_saa_c3.csv", dtype={"items": str}).sort_values("n_items")
    tests = [(f"panel_{int(r.n_items):02d}", "ga_panel", int(r.n_items), r["items"],
              (int(r.cutoff_male), int(r.cutoff_female))) for _, r in panels.iterrows()]
    tests.append(("full_upsit", "baseline", 40, " ".join(f"{i:02d}" for i in range(1, 41)), None))

    data = {label: load_arm(key, ITEMS) for label, key in FIT_ARMS.items()}
    Xe, ye, sexe = load_arm(EVAL_ARM, ITEMS)
    for label, key in FIT_ARMS.items():
        y = data[label][1]
        print(f"fit on {key}: n={len(y)} ({int((y == 1).sum())} SAA+ / {int((y == 0).sum())} SAA-)")

    rows = []
    for model, model_type, n_items, items, summary_cuts in tests:
        idx = [int(i) - 1 for i in items.split()]
        row = dict(model=model, model_type=model_type, n_items=n_items, items=items)
        for label, (X, y, sex) in data.items():
            _, _, cM, cF = best_cutoffs(X[:, idx], y, sex)
            tag = "balanced" if label == "balanced" else "unbalanced"
            row[f"cut_M_{tag}"], row[f"cut_F_{tag}"] = int(cM), int(cF)
            row[f"bacc_macro_{tag[:3]}"] = metrics(Xe, ye, sexe, idx, cM, cF)["bacc_macro"]
        # Re-fitting on the balanced set must reproduce the panel's own cut-offs.
        if summary_cuts and summary_cuts != (row["cut_M_balanced"], row["cut_F_balanced"]):
            raise SystemExit(f"{model}: summary cut-offs {summary_cuts} are not reproduced on the balanced set")
        rows.append(row)

    res = pd.DataFrame(rows)
    print(res.drop(columns=["items"]).round(4).to_string(index=False))
    out = RESULTS_DIR / "c3_balancing_sensitivity.csv"
    res.to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
