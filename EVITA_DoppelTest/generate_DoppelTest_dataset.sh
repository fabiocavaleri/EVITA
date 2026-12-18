#!/usr/bin/env bash
#
# DoppelTest's own baseline on Apollo: repetitions of DoppelTest's search (main_ga.py, unchanged), one after the other.
#
# Usage (from anywhere; DoppelTest's Python 3.8 environment active):
#   source .venv38/bin/activate
#   [HOURS=<hours>] [MAP=<map>] [APOLLO_CPUS=<cpu-list>] [CONVERT=0] [DETECT_VIOLATIONS=0] [COMPRESS_RECORDS=0] [POSTPROCESS_WORKERS=<n>] \
#       bash EVITA_DoppelTest/generate_DoppelTest_dataset.sh <start_repetition> <number_of_repetitions>
#
# HOURS (optional) is the duration of each run in hours (default: RUN_FOR_HOUR in config.py; decimals allowed, e.g.
# HOURS=0.33 for 20 minutes).
# MAP (optional) is DoppelTest's map, a folder of EVITA_DoppelTest/data/maps (default: the map of HD_MAP_PATH in
# config.py). It must be the map Apollo loads (--map_dir in Apollo's global_flagfile.txt): checked before every run.
# APOLLO_CPUS (optional) gives Apollo's containers their own cores, e.g. APOLLO_CPUS=2-15: split among the containers,
# each pinned to its share when DoppelTest creates it (as for EVITA's runs).
# After each successful run, with all cores (the run is over) and EVITA's environment (.venv310):
#   1. its scenarios are converted for EVITA's evaluation (scripts/convert_doppeltest_runs.py; CONVERT=0 skips it),
#   2. its traffic-rule violations are detected (scripts/apollo_violations.py, DoppelTest's oracles;
#      DETECT_VIOLATIONS=0 skips it; it needs the converted scenarios),
#   3. its record files are compressed, about 10x and lossless (scripts/compress_records.py; COMPRESS_RECORDS=0 skips
#      it; a run is compressed only once converted, since the conversion reads the raw records).
# POSTPROCESS_WORKERS sets the parallelism of both (default: all cores). A failure is logged and counted; the next
# repetitions still run.
# MAX_ADC_COUNT and SCENARIO_UPPER_LIMIT stay as in config.py (EVITA takes them from there too, on Apollo).
#
# Every repetition gets its own folder, next to EVITA's Apollo results:
#   results/Main-Experiment/Apollo/DoppelTest/<map>/DoppelTest_RUN_FOR_<h>_HOURS_SCENARIO_MAP_<map>_REPETITION_<k>_<time>/
#   logs/Main-Experiment/Apollo/DoppelTest/<map>/<same name>.log
# with DoppelTest's records (Generation_*/Scenario_*) and summary.csv (violations), run_parameters.json (with
# main_ga.py's GA hyperparameters), a copy of config.py, main_ga.py's log.bin and hof.bin, and run_completed.json once
# the run is over. A completed repetition is skipped; an interrupted one is moved
# to _incomplete/ and repeated, so the script can be restarted safely.
#
# Example:
#   ./generate_DoppelTest_dataset.sh 1 10
#   HOURS=3 ./generate_DoppelTest_dataset.sh 11 5

set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: [HOURS=<hours>] [MAP=<map>] [APOLLO_CPUS=<cpu-list>] [CONVERT=0] [DETECT_VIOLATIONS=0] [COMPRESS_RECORDS=0] [POSTPROCESS_WORKERS=<n>] $0 <start_repetition> <number_of_repetitions>" >&2
    echo "       (the map comes from MAP or config.py: no map argument)" >&2
    exit 1
fi
start_repetition="$1"
number_of_repetitions="$2"
for value in "$start_repetition" "$number_of_repetitions"; do
    if ! [[ "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "Error: <start_repetition> and <number_of_repetitions> must be positive integers, not: $value" >&2
        exit 1
    fi
done

# Run from EVITA_DoppelTest (main_ga.py uses paths relative to it); results and logs go to the repository root
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repository_root="$(dirname "$script_dir")"
cd "$script_dir"

# DoppelTest's baseline runs as published, with its Python 3.8 environment
python_bin="${DOPPELTEST_PYTHON:-python}"
if ! "$python_bin" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 8) else 1)' 2>/dev/null; then
    echo "Error: DoppelTest's baseline needs its Python 3.8 environment: source .venv38/bin/activate" >&2
    echo "       (create it with: bash setup.sh --with-doppeltest-baseline)" >&2
    exit 1
fi

# Defaults from config.py
read -r default_hours default_map < <(env -u PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION "$python_bin" run_main_ga.py --defaults)
hours="${HOURS:-$default_hours}"
map="${MAP:-$default_map}"
if ! [[ "$hours" =~ ^[0-9]+([.][0-9]+)?$ ]] || ! awk -v h="$hours" 'BEGIN { exit !(h > 0) }'; then
    echo "Error: HOURS must be a positive number of hours, not: $hours" >&2
    exit 2
fi
if [[ ! -f "data/maps/$map/base_map.bin" ]]; then
    echo "Error: no DoppelTest map '$map' (expected data/maps/$map/base_map.bin)" >&2
    exit 2
fi

if [[ -n "${APOLLO_CPUS:-}" ]]; then
    if ! taskset -c "$APOLLO_CPUS" true 2>/dev/null; then
        echo "Error: invalid CPU list in APOLLO_CPUS: $APOLLO_CPUS" >&2
        exit 2
    fi
    export APOLLO_CPUS
fi

# Post-processing after each run (see CONVERT and COMPRESS_RECORDS above)
convert="${CONVERT:-1}"
compress_records="${COMPRESS_RECORDS:-1}"
detect_violations="${DETECT_VIOLATIONS:-1}"
for value in "$convert" "$compress_records" "$detect_violations"; do
    [[ "$value" == "0" || "$value" == "1" ]] || { echo "Error: CONVERT, DETECT_VIOLATIONS and COMPRESS_RECORDS must be 0 or 1" >&2; exit 2; }
done
postprocess_workers="${POSTPROCESS_WORKERS:-$(nproc)}"
[[ "$postprocess_workers" =~ ^[1-9][0-9]*$ ]] || { echo "Error: POSTPROCESS_WORKERS must be a positive integer" >&2; exit 2; }
evita_python="$repository_root/.venv310/bin/python"
if [[ "$convert" == "1" || "$compress_records" == "1" ]] && [[ ! -x "$evita_python" ]]; then
    echo "Error: the conversion and the compression need EVITA's environment ($evita_python; bash setup.sh)" >&2
    exit 2
fi
postprocess_failures=0

output_parent_dir="$repository_root/results/Main-Experiment/Apollo/DoppelTest/$map"
log_parent_dir="$repository_root/logs/Main-Experiment/Apollo/DoppelTest/$map"
mkdir -p "$output_parent_dir" "$log_parent_dir"

completed_runs=0
skipped_runs=0
failed_runs=0
end_repetition=$((start_repetition + number_of_repetitions - 1))

for ((repetition = start_repetition; repetition <= end_repetition; repetition++)); do
    prefix="DoppelTest_RUN_FOR_${hours}_HOURS_SCENARIO_MAP_${map}_REPETITION_${repetition}_"

    # A completed run of this repetition: skip it; an interrupted one: move it aside, then repeat it
    completed=""
    for folder in "$output_parent_dir/$prefix"*; do
        [[ -d "$folder" ]] || continue
        if [[ -f "$folder/run_completed.json" ]]; then
            completed="$folder"
        else
            mkdir -p "$output_parent_dir/_incomplete"
            mv "$folder" "$output_parent_dir/_incomplete/"
            echo "Moved the interrupted run $(basename "$folder") to _incomplete/"
        fi
    done
    if [[ -n "$completed" ]]; then
        skipped_runs=$((skipped_runs + 1))
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] SKIPPED (already completed): $(basename "$completed")"
        continue
    fi

    experiment_name="${prefix}$(date +"%Y%m%d%H%M%S")"
    output_folder="$output_parent_dir/$experiment_name"
    log_file="$log_parent_dir/$experiment_name.log"

    echo "=================================================================="
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] Run $((repetition - start_repetition + 1))/${number_of_repetitions}"
    echo "  Map:         ${map}"
    echo "  Repetition:  ${repetition}"
    echo "  Time budget: ${hours}h"
    echo "  Apollo CPUs: ${APOLLO_CPUS:-not pinned}"
    echo "  Output name: ${output_folder}"
    echo "  Log file:    ${log_file}"
    echo "=================================================================="

    set +e
    # DoppelTest runs as published: protobuf's own (C++) implementation, as DoppelTest's environment installs it. The
    # pure-Python one (PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python, which EVITA's newer environment needs) would make
    # DoppelTest's record analysis after every scenario many times slower
    env -u PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION "$python_bin" run_main_ga.py --output-folder "$output_folder" --hours "$hours" --map "$map" \
        2>&1 | tee "$log_file"
    pipeline_status=("${PIPESTATUS[@]}")
    set -e

    if (( pipeline_status[0] != 0 )); then
        failed_runs=$((failed_runs + 1))
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] FAILED (exit ${pipeline_status[0]}): ${experiment_name}" | tee -a "$log_file" || true
    elif (( pipeline_status[1] != 0 )); then
        failed_runs=$((failed_runs + 1))
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] FAILED: tee could not write the log correctly: ${experiment_name}" >&2
    else
        completed_runs=$((completed_runs + 1))
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] DONE: ${experiment_name}"

        # The run is over: convert it, then compress its records, before the next repetition
        if [[ "$convert" == "1" ]]; then
            echo "[$(date +"%Y-%m-%d %H:%M:%S")] Converting ${experiment_name} (${postprocess_workers} workers)" | tee -a "$log_file"
            set +e
            PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python "$evita_python" "$repository_root/scripts/convert_doppeltest_runs.py" \
                "$output_folder" --workers "$postprocess_workers" 2>&1 | tee -a "$log_file"
            step_status=${PIPESTATUS[0]}
            set -e
            if (( step_status != 0 )); then
                postprocess_failures=$((postprocess_failures + 1))
                echo "[$(date +"%Y-%m-%d %H:%M:%S")] WARNING: the conversion failed (exit ${step_status}); its records stay uncompressed" | tee -a "$log_file"
            fi
        fi
        if [[ "$detect_violations" == "1" && "$convert" == "1" ]]; then
            echo "[$(date +"%Y-%m-%d %H:%M:%S")] Detecting the violations of ${experiment_name}" | tee -a "$log_file"
            set +e
            env -u PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION "$python_bin" "$repository_root/scripts/apollo_violations.py" "$output_folder" \
                --workers "$postprocess_workers" 2>&1 | tee -a "$log_file"
            step_status=${PIPESTATUS[0]}
            set -e
            if (( step_status != 0 )); then
                postprocess_failures=$((postprocess_failures + 1))
                echo "[$(date +"%Y-%m-%d %H:%M:%S")] WARNING: violation detection failed (exit ${step_status})" | tee -a "$log_file"
            fi
        fi
        if [[ "$compress_records" == "1" ]]; then
            echo "[$(date +"%Y-%m-%d %H:%M:%S")] Compressing the records of ${experiment_name}" | tee -a "$log_file"
            set +e
            "$evita_python" "$repository_root/scripts/compress_records.py" "$output_folder" --workers "$postprocess_workers" 2>&1 | tee -a "$log_file"
            step_status=${PIPESTATUS[0]}
            set -e
            if (( step_status != 0 )); then
                postprocess_failures=$((postprocess_failures + 1))
                echo "[$(date +"%Y-%m-%d %H:%M:%S")] WARNING: compressing the records failed (exit ${step_status})" | tee -a "$log_file"
            fi
        fi
    fi
    echo
done

echo "##################################################################"
echo "DoppelTest baseline summary (map ${map}, ${hours}h per run)"
echo "  Successful runs: ${completed_runs}"
echo "  Skipped runs:    ${skipped_runs}"
echo "  Failed runs:     ${failed_runs}"
echo "  Post-processing failures (conversion, violations, compression): ${postprocess_failures}"
echo "  Planned runs:    ${number_of_repetitions}"
echo "##################################################################"

if (( failed_runs > 0 || postprocess_failures > 0 )); then
    echo "Finished with errors. Logs saved under: ${log_parent_dir}/" >&2
    exit 1
fi
echo "All DoppelTest runs completed successfully."
echo "Logs saved under: ${log_parent_dir}/"
echo "Results saved under: ${output_parent_dir}/"
