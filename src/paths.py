"""Every file location used by the pipeline, in one place.

Inputs
    PPMI_RAW_DIR   folder holding the 12 raw PPMI CSV files listed in README.md, named as
                   downloaded (<name>_<date>.csv)            (default: <repo>/ppmi_raw)
Outputs
    OUTPUT_DIR     everything the pipeline writes (default: <repo>/outputs)

Nothing else needs configuring. Folders under OUTPUT_DIR that hold participant-level
data (checkpoint/, data/, cohort/) must never be shared or committed (PPMI Data Use
Agreement); .gitignore excludes the whole OUTPUT_DIR.
"""
import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("PPMI_RAW_DIR", REPO / "ppmi_raw")).expanduser().resolve()
OUT = Path(os.environ.get("OUTPUT_DIR", REPO / "outputs")).expanduser().resolve()

# participant-level (never share)
CHECKPOINT = OUT / "checkpoint" / "ppmi_checkpoint.csv"   # prepared PPMI table
DATA = OUT / "data"                                       # split registry and analysis datasets
COHORT = OUT / "cohort"                                   # cohort list and Table 1 source tables

# aggregate results
RESULTS = OUT / "results"                  # genetic algorithm, inference, sensitivity analyses
REPEATED_SPLITS = RESULTS / "repeated_splits"
COMPARATORS = RESULTS / "comparators.csv"     # 40-item and age-and-sex comparators
CROSSCULTURAL = OUT / "crosscultural"      # internationally portable test
TABLES = OUT / "tables"                    # the paper's tables and supplementary tables (CSV)
LOGS = OUT / "logs"

RESOURCES = REPO / "resources"
ODOUR_NAMES_CSV = RESOURCES / "upsit_odour_names.csv"


def raw_file(name: str) -> Path:
    """The raw PPMI file <name>_<download date>.csv (or <name>.csv) in RAW_DIR."""
    pat = re.compile(re.escape(name) + r"(_\d{1,2}[A-Z][a-z]{2}\d{4})?\.csv")
    similar = sorted(p.name for p in RAW_DIR.glob(name + "*") if p.is_file())
    hits = [n for n in similar if pat.fullmatch(n)]
    if len(hits) != 1:
        found = ", ".join(hits) if hits else "none"
        near = "" if hits or not similar else f"; similar names: {', '.join(similar)}"
        raise SystemExit(f"need exactly one {name}_{{date}}.csv (date as PPMI writes it: day, month, year, "
                         f"e.g. 1Jan2026) in {RAW_DIR} (found: {found}{near}); "
                         "see README.md, 'Data', and set PPMI_RAW_DIR")
    return RAW_DIR / hits[0]
