#!/usr/bin/env python3
"""Compare the outputs of run_all.sh with the results reported in the paper.

expected/manifest.tsv lists the output files (paths relative to OUTPUT_DIR) with the
SHA-256 of the version behind the paper: everything in tables/, results/ and
crosscultural/, and the participant-level files in data/ and cohort/ (only their hashes
are listed; the files themselves are never shared). The prepared PPMI table in
checkpoint/ and the logs are not listed. Every file is compared byte for byte.

    OUTPUT_DIR=/path/used/for/the/run python verify.py     # OUTPUT_DIR defaults to ./outputs
Exit status 0 when every file matches.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
MANIFEST = REPO / "expected" / "manifest.tsv"


def main() -> int:
    out = Path(os.environ.get("OUTPUT_DIR", REPO / "outputs")).expanduser().resolve()
    entries = [line.split("\t") for line in MANIFEST.read_text().splitlines()
               if line.strip() and not line.startswith("#")]
    ok = bad = missing = 0
    for rel, expected in entries:
        p = out / rel
        if not p.exists():
            print(f"MISSING    {rel}")
            missing += 1
        elif hashlib.sha256(p.read_bytes()).hexdigest() == expected:
            ok += 1
        else:
            print(f"DIFFERENT  {rel}")
            bad += 1
    print(f"\n{ok} of {len(entries)} outputs match the published results"
          + (f"; {bad} differ" if bad else "") + (f"; {missing} missing" if missing else "") + ".")
    return 0 if bad == missing == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
