# Shortened smell tests to predict α-synuclein seed amplification assay status

Code for the paper *Shortened smell tests to predict alpha-synuclein seed amplification
assay status* (Ravazio, Mitchell, Mattjie, Meyer, Barros, Noyce). It uses data from the
Parkinson's Precision Medicine Initiative (PPMI; formerly the Parkinson's Progression
Markers Initiative) to find short subsets of the 40-item University of Pennsylvania Smell
Identification Test (UPSIT, Revised form) that predict α-synuclein seed amplification
assay (αsyn-SAA) status.

One command rebuilds every result in the paper from the raw PPMI files and then checks
each output against the published version. No PPMI data are included. The analysis steps
are described in [PIPELINE.md](PIPELINE.md).

## 1. Install

Python 3.10 with the pinned packages, and bash 4.3 or later:

```bash
git clone https://github.com/Malta-Lab/short-upsit-saa.git && cd short-upsit-saa
conda env create -f environment.yml && conda activate short-upsit-saa
# or
python3.10 -m venv .venv && .venv/bin/pip install -r requirements.txt
export PY="$PWD/.venv/bin/python"     # tell run_all.sh which Python to use
```

The genetic algorithm uses DEAP 1.4.1; other versions may find different tests.
`run_all.sh` stops if the main packages differ from `requirements.txt`. The results were
reproduced on Linux (x86_64, Python 3.10.19); on other platforms the last digits of some
floating-point results may differ.

## 2. Data

PPMI data are available to approved researchers at
<https://www.ppmi-info.org/access-data-specimens/download-data> under the PPMI Data Use
Agreement, which does not allow redistribution. The paper used the PPMI release of
19 May 2026. Download these 12 study-data files into one folder and keep the names as
downloaded (`{date}` is the download date PPMI adds to each name):

- `Age_at_visit_{date}.csv`
- `University_of_Pennsylvania_Smell_Identification_Test_UPSIT_{date}.csv`
- `SAA_Biospecimen_Analysis_Results_{date}.csv`
- `Participant_Status_{date}.csv`
- `Demographics_{date}.csv`
- `Socio-Economics_{date}.csv`
- `Montreal_Cognitive_Assessment__MoCA__{date}.csv`
- `MDS-UPDRS_Part_III_{date}.csv`
- `REM_Sleep_Behavior_Disorder_Screening_Questionnaire_{date}.csv`
- `PD_Diagnosis_History_{date}.csv`
- `Clinical_Diagnosis_{date}.csv`
- `Vital_Signs_{date}.csv`

`expected/ppmi_raw_files.sha256` gives the SHA-256 of each file used for the paper, and
the first step warns if yours differ. Files from another PPMI release give slightly
different numbers.

## 3. Run

```bash
PPMI_RAW_DIR=/path/to/the/12/files ./run_all.sh
```

Results are written to `./outputs` (set `OUTPUT_DIR` to change this). With `JOBS=8`, the
default, the run takes about 75 minutes. Every random step is seeded, so the results do
not depend on `JOBS`. Other settings are listed at the top of `run_all.sh`.

The paper's tables and supplementary tables are written to `outputs/tables/`. The other
output folders contain participant-level PPMI data and must not be shared.

## 4. Check

`run_all.sh` ends by running `verify.py`, which compares every output with the published
version byte for byte and ends with `N of N outputs match the published results.` To run
it again:

```bash
OUTPUT_DIR=/path/used/for/the/run "${PY:-python}" verify.py    # OUTPUT_DIR defaults to ./outputs
```

## Acknowledgements

Data used in the preparation of this work were obtained from the Parkinson's Precision
Medicine Initiative (PPMI) database (<https://www.ppmi-info.org/access-data-specimens/download-data>),
RRID:SCR_006431. For up-to-date information on the study, visit <https://www.ppmi-info.org>.

## License

The code is released under the MIT licence (see `LICENSE`). The UPSIT is a commercial
test (Sensonics International). Its item names, wherever they appear in this repository
(mainly `resources/upsit_odour_names.csv`), are listed only so that the tables can name
the odours, and are not covered by the MIT licence. PPMI data are subject to the
PPMI Data Use Agreement.
