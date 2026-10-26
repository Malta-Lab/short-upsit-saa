"""Genetic-algorithm selection of short UPSIT panels that detect SAA positivity.

The panel is developed on the C3 Discovery set (hyposmia-enriched controls) and its
cut-offs are then applied unchanged to C3 Validation, C1 (PD) and C2 (iRBD). Nothing
about the evaluation sets informs panel selection or cut-off choice.

Search: NSGA-II (DEAP) over binary masks of the 40 items, with two objectives, both
maximised: sex-macro balanced accuracy on Discovery and minus the panel size. One run
therefore yields the whole performance-versus-length Pareto front, from which the best
panel of each length is taken.

Classifier: a panel's score is the number of its items answered correctly; a participant
is predicted SAA-positive when score <= cut-off. Cut-offs are sex-specific, each chosen to
maximise balanced accuracy in that sex; fitness is the mean of the male and female
balanced accuracies (sex-macro).

Input: the analysis datasets in OUTPUT_DIR/data (build_datasets.py).
Output: OUTPUT_DIR/results/pareto_saa_c3_seed<seed>.csv, one row per distinct panel on
the final front, with its cut-offs and its metrics on every evaluation set.

run_all.sh step 3 runs it once per seed (41-50):
    python src/genetic_algorithm.py --seed 41 --dataset_train c3_develop_train \
        --pop_size 1000 --n_gen 80 --patience 20 --max_features 40 \
        --dataset_eval c3_develop_test c1_pd_eval c2_irbd_eval
"""

from __future__ import annotations

import random
from argparse import ArgumentParser
from functools import partial

import numpy as np
import pandas as pd
from deap import base, creator, tools
from deap.tools.emo import assignCrowdingDist, sortNondominated
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score

from data_access import load_data  # noqa: E402
import paths  # noqa: E402

CXPB, MUTPB = 0.8, 0.2
TARGET = "SAA_SAA-Status-bin"
SEX_COL = "DEMO_SEX"


def parse_args():
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataset_train", default="c3_develop_train")
    p.add_argument("--dataset_eval", nargs="*",
                   default=["c3_develop_test", "c1_pd_eval", "c2_irbd_eval"])
    p.add_argument("--max_features", type=int, default=40,
                   help="hard cap on panel size; the size objective handles the rest")
    p.add_argument("--pop_size", type=int, default=1000)
    p.add_argument("--n_gen", type=int, default=80)
    p.add_argument("--patience", type=int, default=20)
    return p.parse_args()


def male_mask(sex_vec) -> np.ndarray:
    arr = np.asarray(sex_vec)
    if np.issubdtype(arr.dtype, np.number):
        return arr == 1
    return pd.Series(arr).astype(str).str.upper().str.strip().isin(["1", "M", "MALE"]).to_numpy()


def item_columns(df) -> list[str]:
    return [c for c in df.columns
            if c.startswith("UPSIT_SCENT-") and c.endswith("-CORRECT")]


def load_arm(key: str, cols: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = load_data(key)
    missing = [c for c in cols + [TARGET, SEX_COL] if c not in df.columns]
    if missing:
        raise SystemExit(f"{key} is missing columns: {missing}")
    sub = df[cols + [TARGET, SEX_COL]].apply(pd.to_numeric, errors="coerce")
    if sub[cols].isna().any().any():
        raise SystemExit(f"{key} has missing item values; build_datasets.py imputes these")
    if sub[TARGET].isna().any():
        raise SystemExit(f"{key} has missing target values")
    return sub[cols].to_numpy(float), sub[TARGET].to_numpy(int), sub[SEX_COL].to_numpy()


def best_cutoffs(X, y, sex):
    """Sex-specific cut-offs (score <= c predicts SAA+) maximising balanced accuracy."""
    sums = X.sum(1)
    mM = male_mask(sex)
    mF = ~mM
    bestM = bestF = 0.0
    cutM = cutF = 0
    for c in range(X.shape[1] + 1):
        pred = (sums <= c).astype(int)
        if mM.any():
            b = balanced_accuracy_score(y[mM], pred[mM])
            if b > bestM:
                bestM, cutM = b, c
        if mF.any():
            b = balanced_accuracy_score(y[mF], pred[mF])
            if b > bestF:
                bestF, cutF = b, c
    return bestM, bestF, cutM, cutF


def eval_genome(g, X, y, sex, max_f):
    """Objectives: (sex-macro balanced accuracy, -panel size). Both maximised."""
    idx = [i for i, b in enumerate(g) if b]
    if not idx or len(idx) > max_f:
        return 0.0, -40.0
    bM, bF, cM, cF = best_cutoffs(X[:, idx], y, sex)
    g.cut_M, g.cut_F = cM, cF
    return (bM + bF) / 2.0, -float(len(idx))


def frontier_quality(front) -> float:
    return max(ind.fitness.values[0] for ind in front)


def run_ga(X, y, sex, features, args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.pop_size < 4 or args.pop_size % 4:
        raise SystemExit("--pop_size must be >= 4 and divisible by 4")

    if not hasattr(creator, "FitnessSaaSize"):
        creator.create("FitnessSaaSize", base.Fitness, weights=(1.0, 1.0))
    if not hasattr(creator, "IndividualSaa"):
        creator.create("IndividualSaa", list, fitness=creator.FitnessSaaSize)

    tb = base.Toolbox()
    tb.register("attr", random.randint, 0, 1)
    tb.register("individual", tools.initRepeat, creator.IndividualSaa, tb.attr, n=len(features))
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("evaluate", partial(eval_genome, X=X, y=y, sex=sex, max_f=args.max_features))
    tb.register("mate", tools.cxTwoPoint)
    tb.register("mutate", tools.mutFlipBit, indpb=0.05)
    tb.register("select", tools.selNSGA2)

    pop = tb.population(args.pop_size)
    print(f"evaluating initial population of {args.pop_size} ...", flush=True)
    for ind in pop:
        ind.fitness.values = tb.evaluate(ind)
    pop = tb.select(pop, args.pop_size)

    best = frontier_quality(sortNondominated(pop, len(pop), first_front_only=True)[0])
    no_imp = 0
    for gen in range(1, args.n_gen + 1):
        assignCrowdingDist(pop)
        offspring = [tb.clone(i) for i in tools.selTournamentDCD(pop, len(pop))]
        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < CXPB:
                tb.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values
        for m in offspring:
            if random.random() < MUTPB:
                tb.mutate(m)
                del m.fitness.values
        for ind in [i for i in offspring if not i.fitness.valid]:
            ind.fitness.values = tb.evaluate(ind)

        pop = tb.select(pop + offspring, args.pop_size)
        front = sortNondominated(pop, len(pop), first_front_only=True)[0]
        q = frontier_quality(front)
        if q > best + 1e-9:
            best, no_imp = q, 0
        else:
            no_imp += 1
        if gen % 10 == 0 or no_imp >= args.patience:
            print(f"  gen {gen:3d}  best sex-macro bacc {best:.4f}  "
                  f"front size {len(front)}  no-improve {no_imp}", flush=True)
        if no_imp >= args.patience:
            print(f"  early stop at generation {gen}", flush=True)
            break

    return sortNondominated(pop, len(pop), first_front_only=True)[0]


def metrics(X, y, sex, idx, cutM, cutF) -> dict:
    """Metrics of a fixed panel with fixed sex-specific cut-offs on one data set."""
    sums = X[:, idx].sum(1)
    mM = male_mask(sex)
    pred = np.where(mM, (sums <= cutM).astype(int), (sums <= cutF).astype(int))
    out = {}
    for label, m in [("macro", np.ones(len(y), bool)), ("male", mM), ("female", ~mM)]:
        if m.sum() == 0 or len(np.unique(y[m])) < 2:
            out[f"bacc_{label}"] = np.nan
            out[f"sens_{label}"] = np.nan
            out[f"spec_{label}"] = np.nan
            continue
        if label == "macro":
            bM = balanced_accuracy_score(y[mM], pred[mM]) if mM.any() and len(np.unique(y[mM])) > 1 else np.nan
            bF = balanced_accuracy_score(y[~mM], pred[~mM]) if (~mM).any() and len(np.unique(y[~mM])) > 1 else np.nan
            out["bacc_macro"] = np.nanmean([bM, bF])
        else:
            out[f"bacc_{label}"] = balanced_accuracy_score(y[m], pred[m])
        out[f"sens_{label}"] = recall_score(y[m], pred[m], zero_division=0)
        tn, fp, _fn, _tp = confusion_matrix(y[m], pred[m], labels=[0, 1]).ravel()
        out[f"spec_{label}"] = tn / (tn + fp) if (tn + fp) else 0.0
    return out


def main():
    args = parse_args()
    outdir = paths.RESULTS
    outdir.mkdir(parents=True, exist_ok=True)

    train_df = load_data(args.dataset_train)
    features = item_columns(train_df)
    if len(features) != 40:
        raise SystemExit(f"expected 40 UPSIT item columns, found {len(features)}")
    Xtr, ytr, sextr = load_arm(args.dataset_train, features)
    print(f"train: {args.dataset_train}  n={len(ytr)}  "
          f"({int((ytr == 1).sum())} SAA+ / {int((ytr == 0).sum())} SAA-)")

    arms = {k: load_arm(k, features) for k in args.dataset_eval}
    for k, (_X, y, _s) in arms.items():
        print(f"eval:  {k}  n={len(y)}  ({int((y == 1).sum())} SAA+ / {int((y == 0).sum())} SAA-)")

    front = run_ga(Xtr, ytr, sextr, features, args)

    rows = []
    seen = set()
    for ind in front:
        idx = [i for i, b in enumerate(ind) if b]
        if not idx:
            continue
        key = tuple(idx)
        if key in seen:
            continue
        seen.add(key)
        items = [features[i].split("-")[1] for i in idx]
        row = {
            "seed": args.seed,
            "n_items": len(idx),
            "items": " ".join(items),
            "features": ",".join(features[i] for i in idx),
            "cutoff_male": ind.cut_M,
            "cutoff_female": ind.cut_F,
            "train_bacc_macro": ind.fitness.values[0],
        }
        for name, (X, y, sex) in arms.items():
            m = metrics(X, y, sex, idx, ind.cut_M, ind.cut_F)
            short = (name.replace("upsit_", "").replace("c123r_", "").replace("_develop", "")
                         .replace("_eval", ""))
            for k2, v in m.items():
                row[f"{short}_{k2}"] = v
        rows.append(row)

    out = pd.DataFrame(rows).sort_values(["n_items", "train_bacc_macro"],
                                         ascending=[True, False])
    path = outdir / f"pareto_saa_c3_seed{args.seed}.csv"
    out.to_csv(path, index=False)
    print(f"\nPareto front: {len(out)} distinct panels -> {path}")
    show = [c for c in ["n_items", "items", "train_bacc_macro", "c3_test_bacc_macro",
                        "c1_pd_bacc_macro", "c2_irbd_bacc_macro"] if c in out.columns]
    print(out[show].to_string(index=False))


if __name__ == "__main__":
    main()
