#!/usr/bin/env bash
set -Eeuo pipefail

# Usage:
#   [HOURS=<hours>] [CPUS=<cpu-list>] [APOLLO_CPUS=<cpu-list>] [SIMULATOR=frenetix|apollo] [DELETE_RECORDS=1 | COMPRESS_RECORDS=1] ./run_MaxInteractions.sh <start_repetition> <number_of_repetitions> <map_path1> [map_path2 ...]
#
# HOURS (optional) is the duration of each run in hours (default 3; decimals allowed, e.g. HOURS=0.33 for 20 minutes).
#
# APOLLO_CPUS (optional, SIMULATOR=apollo only) gives Apollo's containers their own cores, e.g. APOLLO_CPUS=2-15: the
# cores are split among the containers (one share each, contiguous), each pinned to its share; use cores disjoint from CPUS.
#
# CPUS (optional) pins every run of this script to the given cores, e.g. CPUS=0-3 or CPUS=0,2,4,6,
# and limits the numerical libraries to that many threads. Give each terminal its own, disjoint list.
#
# SIMULATOR (optional) chooses the simulator: frenetix (default) or apollo. With apollo, every map must be the
# converted map of the HD map Apollo runs (EVITA_DoppelTest/data/converted_maps/<map>/<map>.xml; HD_MAP_PATH in
# EVITA_DoppelTest/config.py), and the results go to a separate Apollo folder.
# DELETE_RECORDS=1 (optional, apollo only) deletes each scenario's .record files once its trace is written.
# DETECT_VIOLATIONS (apollo only; default 1, 0 to skip): after each successful run, scripts/apollo_violations.py
# detects the traffic-rule violations (stop sign, traffic light, speeding: DoppelTest's oracles, with .venv38) of every
# usable scenario (scenario_violations.csv; scripts/analysis.py counts them).
# COMPRESS_RECORDS=1 (optional, apollo only) keeps them, compressed (about 10x, lossless): after each successful run,
# scripts/compress_records.py turns every scenario's records into records.tar.xz (--decompress restores them).
#
# Examples:
#   ./run_MaxInteractions.sh 1 10 ../base-scenarios/CHN_Cho-2_2_I-1-1.cr.xml
#   ./run_MaxInteractions.sh 3 5 ../base-scenarios/CHN_Cho-2_2_I-1-1.cr.xml ../base-scenarios/DEU_Cologne-79_2_I-1.cr.xml
#
# The second example executes repetitions 3, 4, 5, 6, and 7
# for each map.

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 <start_repetition> <number_of_repetitions> <map_path1> [map_path2 ...]" >&2
    exit 2
fi

start=$1
number_of_repetitions=$2
shift 2

maps_paths=("$@")

# Validate numeric arguments before arithmetic expansion.
if [[ ! "$start" =~ ^[0-9]+$ ||
      ! "$number_of_repetitions" =~ ^[0-9]+$ ]]; then
    echo "Error: start_repetition and number_of_repetitions must be integers." >&2
    exit 2
fi

# Force base-10 interpretation, avoiding octal numbers such as 08.
start=$((10#$start))
number_of_repetitions=$((10#$number_of_repetitions))

if (( start < 1 || number_of_repetitions < 1 )); then
    echo "Error: both arguments must be greater than zero." >&2
    exit 2
fi

end=$((start + number_of_repetitions - 1))

# Optional CPU pinning (see CPUS above)
cpus="${CPUS:-}"
pin=()
if [[ -n "$cpus" ]]; then
    if ! n_threads=$(taskset -c "$cpus" nproc 2>/dev/null); then
        echo "Error: invalid CPU list in CPUS: $cpus" >&2
        exit 2
    fi
    export OMP_NUM_THREADS=$n_threads MKL_NUM_THREADS=$n_threads OPENBLAS_NUM_THREADS=$n_threads NUMEXPR_NUM_THREADS=$n_threads
    pin=(taskset -c "$cpus")
fi

# Optional simulator (see SIMULATOR above)
simulator="${SIMULATOR:-frenetix}"
case "$simulator" in
    frenetix|apollo) ;;
    *) echo "Error: SIMULATOR must be frenetix or apollo, not: $simulator" >&2; exit 2 ;;
esac
simulator_args=(--simulator "$simulator")
# Optional cores for Apollo's containers (see APOLLO_CPUS above), read by EVITA's Apollo executor
if [[ -n "${APOLLO_CPUS:-}" ]]; then
    if [[ "$simulator" != "apollo" ]]; then
        echo "Error: APOLLO_CPUS applies only with SIMULATOR=apollo" >&2
        exit 2
    fi
    if ! taskset -c "$APOLLO_CPUS" true 2>/dev/null; then
        echo "Error: invalid CPU list in APOLLO_CPUS: $APOLLO_CPUS" >&2
        exit 2
    fi
    export APOLLO_CPUS
fi
if [[ -n "${DELETE_RECORDS:-}" ]]; then
    if [[ "$DELETE_RECORDS" != "1" || "$simulator" != "apollo" ]]; then
        echo "Error: DELETE_RECORDS=1 applies only with SIMULATOR=apollo" >&2
        exit 2
    fi
    simulator_args+=(--delete-records)
fi
# Optional compression of the records after each run (see COMPRESS_RECORDS above)
compress_records=0
compress_script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/compress_records.py"
if [[ -n "${COMPRESS_RECORDS:-}" ]]; then
    if [[ "$COMPRESS_RECORDS" != "1" || "$simulator" != "apollo" ]]; then
        echo "Error: COMPRESS_RECORDS=1 applies only with SIMULATOR=apollo" >&2
        exit 2
    fi
    if [[ -n "${DELETE_RECORDS:-}" ]]; then
        echo "Error: COMPRESS_RECORDS=1 and DELETE_RECORDS=1 exclude each other (one keeps the records compressed, the other deletes them)" >&2
        exit 2
    fi
    if [[ ! -f "$compress_script" ]]; then
        echo "Error: $compress_script not found" >&2
        exit 2
    fi
    compress_records=1
fi
overall_compression_failures=0
# Violation detection after each Apollo run (see DETECT_VIOLATIONS above), with DoppelTest's environment
detect_violations=0
violations_script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/apollo_violations.py"
python38="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.venv38/bin/python"
if [[ "$simulator" == "apollo" && "${DETECT_VIOLATIONS:-1}" != "0" ]]; then
    if [[ ! -x "$python38" || ! -f "$violations_script" ]]; then
        echo "Error: violation detection needs DoppelTest's environment ($python38) and $violations_script (DETECT_VIOLATIONS=0 skips it)" >&2
        exit 2
    fi
    detect_violations=1
fi
overall_violation_failures=0

# Run duration in hours (HOURS, optional; decimals allowed, e.g. HOURS=0.33 for 20 minutes); default 3
time_budget_hours="${HOURS:-3}"
if ! [[ "$time_budget_hours" =~ ^[0-9]+([.][0-9]+)?$ ]] || ! awk -v h="$time_budget_hours" 'BEGIN { exit !(h > 0) }'; then
    echo "Error: HOURS must be a positive number of hours, not: $time_budget_hours" >&2
    exit 2
fi
time_budget_seconds=$(awk -v h="$time_budget_hours" 'BEGIN { printf "%d", h * 3600 }')
time_budget_minutes=$(awk -v h="$time_budget_hours" 'BEGIN { printf "%d", h * 60 }')
total_runs=$(( ${#maps_paths[@]} * number_of_repetitions ))

# Validate all map files before starting experiments.
for map_path in "${maps_paths[@]}"; do
    if [[ ! -f "$map_path" ]]; then
        echo "Error: map file not found: $map_path" >&2
        exit 2
    fi
done

# FrenetiX's results keep their folders; Apollo's go to their own branch
if [[ "$simulator" == "apollo" ]]; then
    log_parent_dir="./logs/Main-Experiment/Apollo/MaxInteractions"
    output_parent_dir="./results/Main-Experiment/Apollo/MaxInteractions"
else
    log_parent_dir="./logs/Main-Experiment/MaxInteractions"
    output_parent_dir="./results/Main-Experiment/MaxInteractions"
fi

mkdir -p "$log_parent_dir" "$output_parent_dir"

overall_completed_runs=0
overall_skipped_runs=0
overall_failed_runs=0
overall_analysis_failures=0
run_count=0

for map_path in "${maps_paths[@]}"; do
    # Derive a clean map name from the file.
    map_name=$(basename -- "$map_path")
    map_name=${map_name%.xml}
    map_name=${map_name%.cr}

    log_dir="${log_parent_dir}/${map_name}"
    output_base_dir="${output_parent_dir}/${map_name}"

    mkdir -p "$log_dir" "$output_base_dir"

    completed_runs=0
    skipped_runs=0
    failed_runs=0

    experiment_name_prefix="MaxInteractions_RUN_FOR_${time_budget_hours}_HOURS_SCENARIO_MAP_${map_name}"

    echo
    echo "##################################################################"
    echo "Processing map: ${map_path}"
    echo "Repetitions: ${start} through ${end}"
    echo "##################################################################"

    for ((j = start; j <= end; j++)); do
        run_count=$((run_count + 1))

        # Skip only if this repetition already finished: a completed run writes
        # performance.csv at the top of its output folder. A folder without it
        # is an interrupted run: it is moved to _incomplete/ and repeated.
        completed_run=""
        while IFS= read -r -d '' run_dir; do
            if [[ -f "${run_dir}/performance.csv" ]]; then
                completed_run="$run_dir"
                break
            fi
            # Move it out of the results, so the analysis never reads it
            incomplete_dir="${output_parent_dir%/}/_incomplete/${map_name}"
            mkdir -p "$incomplete_dir"
            mv -- "$run_dir" "$incomplete_dir/"
            echo "[$(date +"%Y-%m-%d %H:%M:%S")] WARNING: incomplete run moved to ${incomplete_dir}/, repeating it: $(basename -- "$run_dir")"
        done < <(find "$output_base_dir" \
            -mindepth 1 -maxdepth 1 -type d \
            -name "${experiment_name_prefix}_REPETITION_${j}_*" \
            -print0)

        if [[ -n "$completed_run" ]]; then
            echo "[$(date +"%Y-%m-%d %H:%M:%S")] SKIPPED: repetition ${j} already completed for ${map_name}"
            skipped_runs=$((skipped_runs + 1))
            continue
        fi

        experiment_time=$(date +"%Y%m%d%H%M%S")
        experiment_name="MaxInteractions_RUN_FOR_${time_budget_hours}_HOURS_SCENARIO_MAP_${map_name}_REPETITION_${j}_${experiment_time}"

        output_folder="$(realpath -m "${output_base_dir}/${experiment_name}")"
        log_file="${log_dir}/${experiment_name}.log"

        echo "=================================================================="
        echo "[$(date +"%Y-%m-%d %H:%M:%S")] Run ${run_count}/${total_runs}"
        echo "  Map:         ${map_path}"
        echo "  Repetition:  ${j}"
        echo "  Time budget: ${time_budget_hours}h"
        echo "  Output name: ${output_folder}"
        echo "  Log file:    ${log_file}"
        echo "  CPUs:        ${cpus:-all}"
        if [[ "$simulator" == "apollo" ]]; then
            echo "  Apollo CPUs: ${APOLLO_CPUS:-not pinned}"
        fi
        echo "=================================================================="

        # Run the experiment from the repository root.
        # Temporarily disable errexit to handle failures explicitly.
        set +e
        ${pin[@]+"${pin[@]}"} evita --output-folder-name "$output_folder" \
            run --scenario-generator-path . \
            --scenario-generator-module evita.generators.basic_generator \
            --scenario-generator-class EAOnePlusOneGenerator_MaxInteractions \
            --driving-agent-name "$simulator" \
            "${simulator_args[@]}" \
            --time-budget "$time_budget_seconds" \
            --map-file "$map_path" \
            2>&1 | tee "$log_file"

        # Capture both statuses before executing another command.
        pipeline_status=("${PIPESTATUS[@]}")
        status=${pipeline_status[0]}
        tee_status=${pipeline_status[1]}
        set -e

        if (( status != 0 )); then
            failed_runs=$((failed_runs + 1))
            echo "[$(date +"%Y-%m-%d %H:%M:%S")] FAILED (exit ${status}): ${experiment_name}" \
                | tee -a "$log_file" || true
        elif (( tee_status != 0 )); then
            failed_runs=$((failed_runs + 1))
            echo "[$(date +"%Y-%m-%d %H:%M:%S")] FAILED: tee could not write the log correctly: ${experiment_name}" >&2
        else
            completed_runs=$((completed_runs + 1))
            echo "[$(date +"%Y-%m-%d %H:%M:%S")] DONE: ${experiment_name}"

            # The run is over: detect its violations (before compression), with the run's cores (CPUS, or all)
            if (( detect_violations == 1 )); then
                echo "[$(date +"%Y-%m-%d %H:%M:%S")] Detecting the violations of ${experiment_name}" | tee -a "$log_file"
                set +e
                "${pin[@]}" env -u PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION "$python38" "$violations_script" "$output_folder" \
                    --workers "${n_threads:-$(nproc)}" 2>&1 | tee -a "$log_file"
                violation_status=${PIPESTATUS[0]}
                set -e
                if (( violation_status != 0 )); then
                    overall_violation_failures=$((overall_violation_failures + 1))
                    echo "[$(date +"%Y-%m-%d %H:%M:%S")] WARNING: violation detection failed (exit ${violation_status})" | tee -a "$log_file"
                fi
            fi

            # The run is over: compress its records with the run's cores (CPUS, or all), before the next repetition
            if (( compress_records == 1 )); then
                echo "[$(date +"%Y-%m-%d %H:%M:%S")] Compressing the records of ${experiment_name}" | tee -a "$log_file"
                set +e
                "${pin[@]}" python "$compress_script" "$output_folder" --workers "${n_threads:-$(nproc)}" 2>&1 | tee -a "$log_file"
                compression_status=${PIPESTATUS[0]}
                set -e
                if (( compression_status != 0 )); then
                    overall_compression_failures=$((overall_compression_failures + 1))
                    echo "[$(date +"%Y-%m-%d %H:%M:%S")] WARNING: compressing the records failed (exit ${compression_status}); they stay uncompressed" | tee -a "$log_file"
                fi
            fi
        fi

        echo
    done

    overall_completed_runs=$((overall_completed_runs + completed_runs))
    overall_skipped_runs=$((overall_skipped_runs + skipped_runs))
    overall_failed_runs=$((overall_failed_runs + failed_runs))

    echo "=================================================================="
    echo "Experiment summary for map: ${map_path}"
    echo "  Successful: ${completed_runs}"
    echo "  Skipped:    ${skipped_runs}"
    echo "  Failed:     ${failed_runs}"
    echo "  Planned:    ${number_of_repetitions}"
    echo "=================================================================="
done

echo "##################################################################"
echo "Overall MaxInteractions experiment summary"
echo "  Maps processed:    ${#maps_paths[@]}"
echo "  Successful runs:   ${overall_completed_runs}"
echo "  Skipped runs:      ${overall_skipped_runs}"
echo "  Failed runs:       ${overall_failed_runs}"
echo "  Analysis failures: ${overall_analysis_failures}"
if (( compress_records == 1 )); then
    echo "  Compression failures: ${overall_compression_failures}"
fi
if (( detect_violations == 1 )); then
    echo "  Violation detection failures: ${overall_violation_failures}"
fi
echo "  Planned runs:      ${total_runs}"
echo "##################################################################"

if (( overall_failed_runs > 0 || overall_analysis_failures > 0 || overall_compression_failures > 0 || overall_violation_failures > 0 )); then
    echo "Finished with errors. Logs saved under: ${log_parent_dir}/" >&2
    exit 1
fi

echo "All MaxInteractions experiments completed successfully."
echo "Logs saved under: ${log_parent_dir}/"
echo "Results saved under: ${output_parent_dir}/"
