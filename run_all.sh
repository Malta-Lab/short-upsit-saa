#!/usr/bin/env bash
# Reproduce every result of the paper from the raw PPMI files, then check them.
#
#   PPMI_RAW_DIR=/path/to/ppmi/csvs ./run_all.sh
#
# Settings (environment variables):
#   PPMI_RAW_DIR  folder with the 12 raw PPMI CSV files (README.md, "Data")  [<repo>/ppmi_raw]
#   OUTPUT_DIR    where everything is written                                   [<repo>/outputs]
#   JOBS          maximum number of worker processes                            [8]
#   PY            Python interpreter of the pinned environment                  [python, else python3]
#   FROM_STEP     resume from step N (1-8) after a failure                      [1]
#   ALLOW_VERSION_MISMATCH=1  run even if package versions differ from requirements.txt
#
# Run time with JOBS=8 is about 75 minutes, almost all of it in the genetic algorithm
# (steps 3, 5 and 6). Every random step is seeded; the results do not depend on JOBS.
# Needs bash >= 4.3 (on macOS: brew install bash, then `bash run_all.sh`).
set -euo pipefail

if (( BASH_VERSINFO[0] < 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] < 3) )); then
    echo "run_all.sh needs bash >= 4.3 (found $BASH_VERSION); on macOS: brew install bash, then: bash run_all.sh" >&2
    exit 1
fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOBS="${JOBS:-8}"
FROM_STEP="${FROM_STEP:-1}"
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "JOBS must be a positive integer (got '$JOBS')" >&2; exit 1; }
[[ "$FROM_STEP" =~ ^[1-8]$ ]] || { echo "FROM_STEP must be 1-8 (got '$FROM_STEP')" >&2; exit 1; }

# Make every user-supplied location absolute before changing directory.
PY="${PY:-$(command -v python || command -v python3 || true)}"
PY="$(command -v "$PY" 2>/dev/null || true)"
[ -n "$PY" ] || { echo "Python interpreter not found: set PY to the pinned environment's python" >&2; exit 1; }
PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"
RAW_IN="${PPMI_RAW_DIR:-$REPO/ppmi_raw}"
[ -d "$RAW_IN" ] || { echo "PPMI_RAW_DIR not found: $RAW_IN (see README.md, 'Data')" >&2; exit 1; }
export PPMI_RAW_DIR="$(cd "$RAW_IN" && pwd)"
OUT_IN="${OUTPUT_DIR:-$REPO/outputs}"
mkdir -p "$OUT_IN"
export OUTPUT_DIR="$(cd "$OUT_IN" && pwd)"
export JOBS
# One thread per process; hash seed fixed; no packages from the user's site directory.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HEADLINE="9 13"             # test lengths analysed in detail (9 = main test, 13 = longer test)

LOG="$OUTPUT_DIR/logs"
RES="$OUTPUT_DIR/results"
mkdir -p "$LOG" "$RES/repeated_splits"
cd "$REPO/src"

# Warn when outputs or raw data sit inside this repository but are not git-ignored.
for d in "$OUTPUT_DIR" "$PPMI_RAW_DIR"; do
    case "$d/" in "$REPO"/*)
        if git -C "$REPO" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
            git -C "$REPO" check-ignore -q "$d" || \
                echo "WARNING: $d is inside the repository and not git-ignored; it holds PPMI data. Never commit it." >&2
        fi ;;
    esac
done

step() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG/progress.log"; }
run()  { local name=$1; shift; "$PY" "$@" > "$LOG/$name.log" 2>&1 || { step "FAILED: $name (see $LOG/$name.log)"; exit 1; }; }

# Run "<name> <script> [args...]" job lines with at most $JOBS at once; abort if any fails.
parallel_jobs() {
    local pids=() names=() failed=0
    while read -r name script args; do
        [ -z "$name" ] && continue
        while (( $(jobs -rp | wc -l) >= JOBS )); do wait -n || true; done
        # shellcheck disable=SC2086
        "$PY" "$script" $args > "$LOG/$name.log" 2>&1 & pids+=($!); names+=("$name")
    done
    for i in "${!pids[@]}"; do
        wait "${pids[$i]}" || { step "FAILED: ${names[$i]} (see $LOG/${names[$i]}.log)"; failed=1; }
    done
    (( failed == 0 )) || exit 1
}

"$PY" - "$REPO/requirements.txt" <<'PYEOF' | tee "$LOG/environment.log"
import os, sys
from importlib.metadata import version, PackageNotFoundError
print("python", sys.version.split()[0], sys.executable)
# Packages whose version can change a result (the genetic algorithm, numerics, CSV output).
critical = {"numpy", "pandas", "scipy", "scikit-learn", "deap", "tqdm"}
pins = dict(l.split("#")[0].strip().split("==") for l in open(sys.argv[1]) if "==" in l.split("#")[0])
bad = []
for pkg in sorted(critical):
    try:
        have = version(pkg)
    except PackageNotFoundError:
        have = "missing"
    print(f"{pkg:13s} {have:10s} (pinned {pins[pkg]})")
    if have != pins[pkg]:
        bad.append(pkg)
if sys.version_info[:2] != (3, 10):
    bad.append("python 3.10")
if bad:
    print("\nDifferent from requirements.txt: " + ", ".join(bad))
    if os.environ.get("ALLOW_VERSION_MISMATCH") != "1":
        sys.exit("Install the pinned environment (README.md, section 1) or set ALLOW_VERSION_MISMATCH=1 "
                 "to run anyway; verify.py will then show which results differ.")
PYEOF
step "start: raw data $PPMI_RAW_DIR -> $OUTPUT_DIR, JOBS=$JOBS, from step $FROM_STEP"

if (( FROM_STEP <= 1 )); then
    step "1 prepare the PPMI table (12 raw files)"
    run prepare prepare_ppmi_data.py
    grep -A12 '^WARNING' "$LOG/prepare.log" >&2 || true     # raw files differ from the paper's release
fi

if (( FROM_STEP <= 2 )); then
    step "2 cohorts, Discovery/Validation split, analysis datasets, Table 1"
    run cohorts define_cohorts.py
    run registry build_split_registry.py
    run datasets build_datasets.py
    run cohort_list make_cohort_list.py
    run table1 make_table1.py --cohort-file cohort_definition_revised.csv --out demographics_by_cohort_revised.csv
fi

if (( FROM_STEP <= 3 )); then
    step "3 genetic algorithm: 10 seeds (41-50), population 1000, <=80 generations, patience 20"
    rm -f "$RES"/pareto_saa_c3_seed*.csv
    for s in 41 42 43 44 45 46 47 48 49 50; do
        echo "ga_seed$s genetic_algorithm.py --seed $s --dataset_train c3_develop_train --pop_size 1000 --n_gen 80 --patience 20 --max_features 40 --dataset_eval c3_develop_test c1_pd_eval c2_irbd_eval"   # fronts go to OUTPUT_DIR/results (paths.py)
    done | parallel_jobs
fi

if (( FROM_STEP <= 4 )); then
    step "4 baselines, per-length winners (selected on Discovery), inference, sensitivity analyses"
    run baselines evaluate_comparators.py
    run aggregate aggregate_ga_results.py --results-dir "$RES" --select-on train_bacc_macro
    {
        for n in $HEADLINE; do
            echo "paired_$n inference_ci_paired.py --n-items $n"
            echo "paired_${n}_complete inference_ci_paired.py --n-items $n --complete-only"
        done
        echo "operating_point inference_operating_point.py --n-items $HEADLINE"
        echo "balancing balancing_sensitivity.py"
    } | parallel_jobs
fi

if (( FROM_STEP <= 5 )); then
    step "5 repeated splits: 30 re-splits x 2 GA seeds (the longest step)"
    run repeated_splits repeated_splits.py --n-splits 30 --seeds-per-split 2 --jobs "$JOBS" --overwrite \
        --pop-size 1000 --n-gen 80 --patience 20 --max-features 40 --validation-fraction 0.4 \
        --split-seed-base 1000 --balance-seed 42
    grep -q "failed 0" "$LOG/repeated_splits.log" || { step "FAILED: repeated splits (see $LOG/repeated_splits.log)"; exit 1; }
    run summarise_splits summarise_repeated_splits.py --stability-range 8-10
    run robustness replicate_robustness.py --headline $HEADLINE
    run mode_check mode_check.py
fi

if (( FROM_STEP <= 6 )); then
    step "6 internationally portable test (constrained GA), strict-baseline SAA, wider local search"
    mkdir -p "$OUTPUT_DIR/crosscultural"
    run crosscultural_ga crosscultural/01_constrained_ga.py
    run crosscultural_evaluate crosscultural/02_evaluate.py
    run crosscultural_stability crosscultural/03_stability.py
    run baseline_saa baseline_saa_sensitivity.py
    run local_search local_search.py
fi

if (( FROM_STEP <= 7 )); then
    step "7 tables and supplementary tables (CSV)"
    run tables make_tables.py
fi

if (( FROM_STEP <= 8 )); then
    step "8 compare every output with the published results"
    "$PY" "$REPO/verify.py" | tee "$LOG/verify.log"
fi
step "done"
