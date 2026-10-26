"""Local-search helpers used by local_search.py.

Fitness   a vectorised copy of the genetic algorithm's fitness: sex-macro balanced
          accuracy on Discovery at the best per-sex cut-off (score <= cut-off);
climb     best-improvement hill climb over single-odour substitutions (k x (40 - k)
          panels per step), repeated until no substitution improves the fitness;
exact     re-scores a panel with genetic_algorithm.best_cutoffs itself.

This module has no command-line entry point and writes nothing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from genetic_algorithm import best_cutoffs, male_mask  # noqa: E402


class Fitness:
    """Sex-macro balanced accuracy at the best per-sex cutoff (score <= cutoff)."""

    def __init__(self, X, y, sex):
        self.X, self.y = X, y
        m = male_mask(sex)
        self.groups = [(m & (y == 1), m & (y == 0)), (~m & (y == 1), ~m & (y == 0))]

    def __call__(self, idx) -> float:
        s = self.X[:, sorted(idx)].sum(1)
        cuts = np.arange(len(idx) + 1)[:, None]
        out = 0.0
        for pos, neg in self.groups:
            sens = (s[pos][None, :] <= cuts).mean(1)
            spec = (s[neg][None, :] > cuts).mean(1)
            out += ((sens + spec) / 2).max() / 2
        return float(out)


def exact(X, y, sex, idx):
    bM, bF, cM, cF = best_cutoffs(X[:, sorted(idx)], y, sex)
    return (bM + bF) / 2, cM, cF


def climb(fit, idx, n_items=40):
    """Best-improvement single-substitution hill climb. Returns (panel, fitness, steps)."""
    idx, cur, steps = frozenset(idx), fit(idx), 0
    while True:
        best, best_f = None, cur
        for i in sorted(idx):
            for j in range(n_items):
                if j in idx:
                    continue
                cand = (idx - {i}) | {j}
                f = fit(cand)
                if f > best_f + 1e-12:
                    best, best_f = cand, f
        if best is None:
            return idx, cur, steps
        idx, cur, steps = best, best_f, steps + 1
