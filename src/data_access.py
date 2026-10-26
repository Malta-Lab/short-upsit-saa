"""Loader for the five analysis datasets written by build_datasets.py.

The files are data/upsit_c123r_<name>.csv: "c123r" stands for the three cohorts
(C1 PD, C2 iRBD, C3 hyposmia-enriched controls) with the Revised UPSIT only.
"""
import pandas as pd

import paths

PREFIX = "upsit_c123r_"
NAMES = ("c3_develop_train",       # Discovery, class-balanced (n=438): genetic-algorithm training set
         "c3_develop_train_full",  # Discovery, all (n=671)
         "c3_develop_test",        # Validation (n=446)
         "c1_pd_eval",             # PD (n=442)
         "c2_irbd_eval")           # iRBD (n=289)


def load_data(name: str) -> pd.DataFrame:
    """One analysis dataset by name (the 'upsit_c123r_' prefix is optional)."""
    name = name.removeprefix(PREFIX)
    if name not in NAMES:
        raise KeyError(f"unknown dataset {name!r}; expected one of {NAMES}")
    return pd.read_csv(paths.DATA / f"{PREFIX}{name}.csv", low_memory=False)
