"""A wider local search at every length 1-20, compared with the GA's panels.

Each length gets a greedy start plus 30 random starts (seeded by the length), each climbed with the same
best-improvement single-substitution search and the same Discovery fitness; every panel
is re-scored with the trainer's own cut-off rule. Validation, iRBD and PD are reported
for context only: nothing is selected on them.

Result: at 1-9 odours the search returns exactly the GA's panels; at 13 and 16 odours the
GA's panel scores higher, and at 14 the search finds a different panel with the same score.
At 10, 15 and 17 it finds slightly higher-scoring panels (by at most 0.5 points), and it
also finds panels at 11, 12 and 18-20 odours, lengths no GA run returned.

Inputs: data/ (analysis datasets), results/summary_saa_c3.csv.

    python local_search.py      (run_all.sh step 6; JOBS worker processes)

writes results/local_search.csv
"""
from __future__ import annotations

import os
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from local_search_helpers import Fitness, climb, exact  # noqa: E402
from inference_ci_paired import delong_test  # noqa: E402
from odour_names import NAMES  # noqa: E402

import paths  # noqa: E402

DATA, RES = paths.DATA, paths.RESULTS   # analysis datasets / main results
OUT = paths.RESULTS
LENGTHS = tuple(range(1, 21))
N_RANDOM = 30
ITEMS = [f"UPSIT_SCENT-{i:02d}-CORRECT" for i in range(1, 41)]
Y, SEX = "SAA_SAA-Status-bin", "DEMO_SEX"

DISC = pd.read_csv(DATA / "upsit_c123r_c3_develop_train.csv")
X, y, sex = DISC[ITEMS].to_numpy(float), DISC[Y].astype(int).to_numpy(), DISC[SEX].to_numpy()
FIT = Fitness(X, y, sex)


def greedy(k):
    cur = frozenset()
    for _ in range(k):
        cur = max((cur | {j} for j in range(40) if j not in cur), key=FIT)
    return cur


def run(task):
    k, start_no = task
    if start_no == 0:
        start = greedy(k)
    else:
        rng = np.random.default_rng([k, start_no])
        start = frozenset(rng.choice(40, k, replace=False).tolist())
    panel, f, _ = climb(FIT, start)
    return k, start_no, tuple(sorted(panel)), f


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(k, s) for k in LENGTHS for s in range(N_RANDOM + 1)]
    with Pool(int(os.environ.get("JOBS", 8))) as pool:
        found = pool.map(run, tasks)
    best = {}
    for k, _, panel, f in found:
        if k not in best or f > best[k][1] + 1e-12:
            best[k] = (panel, f)

    summary = pd.read_csv(RES / "summary_saa_c3.csv", dtype={"items": str})

    evals = {c: pd.read_csv(DATA / f) for c, f in (("Validation", "upsit_c123r_c3_develop_test.csv"),
                                                      ("iRBD", "upsit_c123r_c2_irbd_eval.csv"),
                                                      ("PD", "upsit_c123r_c1_pd_eval.csv"))}
    rows = []
    for k, (panel, f) in sorted(best.items()):
        ba, cM, cF = exact(X, y, sex, panel)
        ga = summary.loc[summary.n_items == k]
        ga_ba = float(ga.train_bacc_macro.iloc[0]) if len(ga) else np.nan
        r = dict(n_items=k, on_ga_front=bool(len(ga)), ga_discovery_bacc=ga_ba,
                 items=" ".join(f"{i + 1:02d}" for i in panel),
                 odours=", ".join(NAMES[i + 1] for i in panel),
                 cutoff_male=int(cM), cutoff_female=int(cF), discovery_bacc=ba,
                 gain_over_ga=ba - ga_ba, same_as_ga=bool(len(ga)) and " ".join(f"{i + 1:02d}" for i in panel) == ga["items"].iloc[0])
        for c, d in evals.items():
            s = d[[ITEMS[i] for i in panel]].sum(1).to_numpy(float)
            yy, male = d[Y].astype(int).to_numpy(), (d[SEX] == 1).to_numpy()
            pred = np.where(male, s <= cM, s <= cF)
            r[f"{c}_bacc"] = float(np.mean([(pred[g & (yy == 1)].mean() + (~pred[g & (yy == 0)]).mean()) / 2
                                            for g in (male, ~male)]))
            dl = delong_test(yy, -s, -d["UPSIT_TOTAL-CORRECT"].to_numpy(float))
            r[f"{c}_auc"], r[f"{c}_auc_loss"] = dl["auc_a"], -dl["diff"]
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "local_search.csv", index=False)
    print(out.drop(columns=["odours"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
