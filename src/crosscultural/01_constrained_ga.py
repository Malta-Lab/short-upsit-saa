"""Internationally portable test, step 1: the GA restricted to 34 portable odours.

Same settings as the main GA (genetic_algorithm.py: seeds 41-50,
population 1000, <=80 generations, patience 20, up to 40 items, same balanced Discovery
data), but the candidate pool excludes six odours chosen a priori as North-American
confectionery and food odours (items 02, 13, 20, 22, 25, 35).

Input: data/upsit_c123r_c3_develop_train.csv. Output: crosscultural/pareto_constrained.csv
(every panel on each seed's front, in seed order). Uses JOBS worker processes.

    python crosscultural/01_constrained_ga.py      (run_all.sh step 6)
"""
import sys, os
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor, as_completed

R = str(paths.DATA) + "/"
ITEMS = [f"UPSIT_SCENT-{i:02d}-CORRECT" for i in range(1, 41)]
EXCL = {2, 13, 20, 22, 25, 35}                      # chosen a priori: North-American confectionery and food odours
ALLOWED = [i for i in range(40) if (i + 1) not in EXCL]
OUT = str(paths.CROSSCULTURAL)

def run_seed(seed):
    import genetic_algorithm as T
    d = pd.read_csv(R + "upsit_c123r_c3_develop_train.csv")
    feats = [ITEMS[i] for i in ALLOWED]
    X = d[feats].to_numpy(float)
    y = d["SAA_SAA-Status-bin"].astype(int).to_numpy()
    sex = d["DEMO_SEX"].to_numpy()
    args = SimpleNamespace(seed=seed, pop_size=1000, n_gen=80, patience=20, max_features=40)
    front = T.run_ga(X, y, sex, feats, args)
    rows = []
    for ind in front:
        idx = [i for i, b in enumerate(ind) if b]
        if not idx:
            continue
        rows.append(dict(seed=seed, n_items=len(idx),
                         items=" ".join(f"{ALLOWED[i]+1:02d}" for i in idx),
                         cutoff_male=ind.cut_M, cutoff_female=ind.cut_F,
                         train_bacc_macro=ind.fitness.values[0]))
    return rows

if __name__ == "__main__":
    allrows = []
    with ProcessPoolExecutor(max_workers=int(os.environ.get("JOBS", 8))) as ex:
        futs = {ex.submit(run_seed, s): s for s in range(41, 51)}
        done = {}
        for f in as_completed(futs):
            done[futs[f]] = f.result()
            print(f"seed {futs[f]} done", flush=True)
    for s in sorted(done):            # write in seed order, independent of completion order
        allrows += done[s]
    df = pd.DataFrame(allrows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(f"{OUT}/pareto_constrained.csv", index=False)
    print("fronts:", len(df), "distinct:", df["items"].nunique(),
          "lengths:", sorted(df.n_items.unique()))
