# Pipeline

`run_all.sh` runs these steps in order; the scripts are in `src/`.

| Step | Script(s) | What it does |
|---|---|---|
| 1 | `prepare_ppmi_data.py` | Merges the 12 PPMI files into one table (screening and baseline visits combined; inconclusive SAA results dropped) |
| 2 | `define_cohorts.py`, `build_split_registry.py`, `build_datasets.py`, `make_cohort_list.py`, `make_table1.py` | Inclusion criteria and cohorts; Discovery/Validation split of the controls; imputation of 1–2 missing items; class-balanced Discovery subset; Table 1 |
| 3 | `genetic_algorithm.py` | NSGA-II search (DEAP) over the 40 odours, maximising balanced accuracy and minimising the number of odours; 10 seeds |
| 4 | `evaluate_comparators.py`, `aggregate_ga_results.py`, `inference_ci_paired.py`, `inference_operating_point.py`, `balancing_sensitivity.py` | Comparators, best test per length, confidence intervals and paired tests, sensitivity analyses |
| 5 | `repeated_splits.py`, `summarise_repeated_splits.py`, `replicate_robustness.py`, `mode_check.py` | Repeated Discovery/Validation splits and robustness analyses |
| 6 | `crosscultural/01–03`, `baseline_saa_sensitivity.py`, `local_search.py` | Internationally portable test; strictly baseline αsyn-SAA; wider local search |
| 7 | `make_tables.py` | The paper's tables and supplementary tables |
| 8 | `verify.py` | Comparison with the published results |

`Clinical_Diagnosis` and `Vital_Signs` contribute no analysed variable; they only define
which participant visits exist, for the first two boxes of Figure 1.

## Names used in the code

| In the code | In the paper |
|---|---|
| C1, `c1_pd` | PD |
| C2, `c2_irbd` | iRBD |
| C3, `C3_CTRL` | Hyposmia-enriched controls |
| `c123r` | The three cohorts, Revised UPSIT only |
| `c3_develop_train`, `train_*`, `C3_discovery` | Discovery, class-balanced subset |
| `c3_develop_train_full` | Discovery, all participants |
| `c3_develop_test`, `c3_test`, `c3_internal`, `C3_validation`, `val` | Validation |
| panel | A short test (a set of odours with sex-specific cut-offs) |
| scent, odorant | Odour |
| `culture-constrained`, `crosscultural` | Internationally portable test |

Columns ending in `bacc_macro` are the balanced accuracy averaged over men and women, each
at its own cut-off; in the genetic-algorithm files, `sens_macro` and `spec_macro` are
computed over all participants.
