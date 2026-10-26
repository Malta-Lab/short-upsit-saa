"""UPSIT item number (1-40, booklet order, Revised form) -> odour name.

Read from resources/upsit_odour_names.csv, the one list of odour names that every script
uses.

Source: PPMI's annotated code list (Code_List_-__Annotated__{date}) decodes each
SCENT_NN_RESPONSE code (1-4) to an answer option. For every item, the code that PPMI's
UPSIT file scores as correct (one code per item, identical for both forms) decodes to the
name in that file, 40/40. The options listed are the Revised form's, the only form analysed.
"""
import csv

import paths

with open(paths.ODOUR_NAMES_CSV, newline="", encoding="utf-8") as _fh:
    NAMES = {int(r["item"]): r["name"] for r in csv.DictReader(_fh)}
