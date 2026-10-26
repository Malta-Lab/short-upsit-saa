"""Write cohort/cohort_definition_revised.csv: the analysed participants (Revised UPSIT).

One row per participant (C1 PD, C2 iRBD, C3 hyposmia-enriched controls), taken from the
analysis datasets written by build_datasets.py, so the list matches exactly what
the analyses used. `hyposmia` is PPMI's own percentile <= 15th (Brumm norms). Read by make_table1.py
(--cohort-file) and the table scripts.

run_all.sh step 2:   python make_cohort_list.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from data_access import load_data  # noqa: E402

HERE = paths.COHORT
ARMS = [("upsit_c123r_c3_develop_train_full", "C3_CTRL"), ("upsit_c123r_c3_develop_test", "C3_CTRL"),
        ("upsit_c123r_c1_pd_eval", "C1_PD"), ("upsit_c123r_c2_irbd_eval", "C2_iRBD")]


def main():
    parts = []
    for key, grp in ARMS:
        d = load_data(key)
        parts.append(pd.DataFrame({
            "PATNO": d["PATNO"], "group": grp, "saa_positive": d["SAA_SAA-Status-bin"],
            "hyposmia": d["hyposmia"],
            "upsit_percentile": d["upsit_percentile"], "rbdsq": d["rbdsq"],
            "cohort_definition": d["cohortdef"], "enrlhpsm": d["enrlhpsm"],
            "n_missing_items": d["n_missing_items"]}))
    c = pd.concat(parts).sort_values(["group", "PATNO"])
    if not c["PATNO"].is_unique:
        raise SystemExit("duplicate PATNO across arms")
    HERE.mkdir(parents=True, exist_ok=True)
    c.to_csv(HERE / "cohort_definition_revised.csv", index=False)
    print(f"cohort_definition_revised.csv: n={len(c)} {c.group.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
