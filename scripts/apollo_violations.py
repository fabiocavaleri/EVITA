"""
Traffic-rule violations of Apollo's scenarios, by DoppelTest's own oracles (the definition DoppelTest uses): stop sign
(StopSignOracle), traffic light (TrafficSignalOracle) and speeding (SpeedingOracle), run on each vehicle's record files.
The same rule for every framework: EVITA's Apollo runs and DoppelTest's converted runs.

    source .venv38/bin/activate          # DoppelTest's environment: its oracles, its fast protobuf
    env -u PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION python scripts/apollo_violations.py <folder> [<folder> ...] [--workers N] [--force]

--workers defaults to all cores (run it when no experiment runs on the machine). Progress is printed every 10
scenarios. DoppelTest's oracles decode every planning message: with protobuf's pure-Python implementation
(PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python, or .venv310's newer protobuf) it is many times slower; the script warns.

Every folder is searched for completed runs: EVITA's (performance.csv) and DoppelTest's converted runs
(conversion_completed.json). Each usable scenario (<run>/<id>/logs/simulation.db, the ones the analysis reads) gets
<run>/<id>/scenario_violations.csv, one row per violation:
    vehicle_id, container, violation (stop_sign | traffic_light | speeding), oracle (DoppelTest's type), object
    (the sign's or signal's id; for speeding, the lane), time_ns, details
(no row: no violation). One row per vehicle, kind and object: the traffic signal oracle reports a violation at every
message while it lasts, so its repeated entries are merged (the first time kept; their number in details). The records are read where they are: EVITA's <id>/records/, DoppelTest's
Generation_*/Scenario_*/, raw or compressed (records.tar.xz, extracted temporarily). Scenarios with a
scenario_violations.csv are skipped unless --force. scripts/analysis.py aggregates them (scenario_violations.json).
"""
import argparse
import csv
import glob
import gzip
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOPPELTEST = os.path.join(ROOT, "EVITA_DoppelTest")
sys.path.insert(0, DOPPELTEST)

OUTPUT = "scenario_violations.csv"
COLUMNS = ["vehicle_id", "container", "violation", "oracle", "object", "time_ns", "details"]
RECORD_FILE = re.compile(r"(\w*ROUTE_(\d+))\.Scenario_\w+?(\.\d+)?$")
ARCHIVE = "records.tar.xz"
# DoppelTest's oracle types -> the three violation kinds
KINDS = {"stop_sign": "stop_sign", "traffic_signal": "traffic_light", "speed violation": "speeding"}


# ---------- Finding runs, scenarios and their records ----------

def runs_in(folders):
    runs = set()
    for folder in folders:
        for marker in glob.glob(os.path.join(os.path.abspath(folder), "**", "performance.csv"), recursive = True):
            run = os.path.dirname(marker)
            if "/debug/" not in run and "/_incomplete/" not in run:
                runs.add(run)
    return sorted(runs)


def usable_scenarios(run):
    return sorted(os.path.dirname(os.path.dirname(db)) for db in glob.glob(os.path.join(run, "[0-9]" * 5, "logs", "simulation.db")))


def records_source(run, scenario):
    """
    (folder holding the record files, or None; archive holding them, or None) for a usable scenario
    """
    mapping = os.path.join(run, "doppeltest_scenarios.csv")
    if os.path.exists(mapping):                                  # DoppelTest's converted run
        number = str(int(os.path.basename(scenario)))
        with open(mapping, newline = "") as f:
            row = next((r for r in csv.DictReader(f) if r["scenario"].strip() == number), None)
        if row is None:
            return None, None
        source = os.path.join(run, row["generation"].strip(), row["doppeltest_scenario"].strip())
        archive = os.path.join(source, ARCHIVE)
        return source, (archive if os.path.exists(archive) else None)
    archive = os.path.join(scenario, ARCHIVE)                    # EVITA's run
    folders = glob.glob(os.path.join(scenario, "records", "Scenario_*"))
    return (folders[0] if folders else None), (archive if os.path.exists(archive) else None)


def vehicle_ids(scenario):
    """
    {container: vehicle id} from the scenario's trace (EVITA's id, or 30000 + index for DoppelTest's vehicles)
    """
    path = os.path.join(scenario, "trace.json.gz")
    if not os.path.exists(path):
        return {}
    with gzip.open(path, "rt") as f:
        trace = json.load(f)
    return {v["container"]: (v.get("evita_id") if v.get("evita_id") is not None else 30000 + int(v.get("json_index", 0)))
            for v in trace.get("vehicles", [])}


# ---------- The oracles (one worker process) ----------

def init_worker():
    from config import HD_MAP_PATH
    from hdmap.MapParser import MapParser
    MapParser(HD_MAP_PATH)


def oracle_violations(record_files):
    """
    DoppelTest's three oracles on one vehicle's record files (in order): their results, as DoppelTest reports them
    """
    from cyber_record.record import Record
    from framework.oracles.OracleManager import OracleManager
    from framework.oracles.impl.StopSignOracle import StopSignOracle
    from framework.oracles.impl.TrafficSignalOracle import TrafficSignalOracle
    from framework.oracles.impl.SpeedingOracle import SpeedingOracle
    manager = OracleManager()
    for oracle in (StopSignOracle(), TrafficSignalOracle(), SpeedingOracle()):
        manager.register_oracle(oracle)
    for path in record_files:
        for topic, message, t in Record(path).read_messages():
            manager.on_new_message(topic, message, t)
    return manager.get_results()


def rows_of(result, vehicle_id, container):
    oracle = result[0]
    kind = KINDS.get(oracle, oracle)
    if oracle == "speed violation":                              # ('speed violation', ((x, y), text, t))
        position, text, t = result[1]
        lane = text.rsplit(" at ", 1)[-1] if " at " in text else ""
        return [vehicle_id, container, kind, oracle, lane, t, f"{text} at ({position[0]:.1f}, {position[1]:.1f})"]
    _, object_id, t = result[:3]                                 # ('stop_sign' | 'traffic_signal', id, t)
    return [vehicle_id, container, kind, oracle, object_id, t, ""]


def violation_time(result) -> int:
    """
    The time of an oracle's result: ('speed violation', (position, text, t)) or (kind, object, t)
    """
    return result[1][2] if result[0] == "speed violation" else result[2]


def detect(job):
    """
    One scenario: (scenario, number of violations or None, error message)
    """
    run, scenario = job
    source, archive = records_source(run, scenario)
    extracted = None
    try:
        if archive:
            extracted = tempfile.mkdtemp(prefix = "violations_")
            with tarfile.open(archive, "r:xz") as tar:
                tar.extractall(extracted)
            files = [p for p in glob.glob(os.path.join(extracted, "**", "*"), recursive = True) if os.path.isfile(p)]
        elif source and os.path.isdir(source):
            files = [p for p in glob.glob(os.path.join(source, "*")) if os.path.isfile(p)]
        else:
            return scenario, None, "no record files"
        by_container = {}
        for path in sorted(files):
            match = RECORD_FILE.search(os.path.basename(path))
            if match:
                by_container.setdefault(match.group(1), []).append(path)
        if not by_container:
            return scenario, None, "no record files"
        ids = vehicle_ids(scenario)
        rows = []
        for container in sorted(by_container):
            # One violation per vehicle, kind and object (traffic light, stop sign, lane): DoppelTest's traffic signal oracle
            # records one entry per message while the condition holds (a vehicle on the stop line of a red light), as its
            # violation tracker keeps one per object; the first time is kept, the number of entries goes in the details
            first = {}
            for result in sorted(oracle_violations(by_container[container]), key = violation_time):
                row = rows_of(result, ids.get(container, ""), container)
                key = (row[2], row[4])
                if key in first:
                    first[key][1] += 1
                else:
                    first[key] = [row, 1]
            for row, entries in first.values():
                if entries > 1:
                    row[6] = (row[6] + "; " if row[6] else "") + f"{entries} oracle entries"
                rows.append(row)
        partial = os.path.join(scenario, OUTPUT + ".partial")
        with open(partial, "w", newline = "") as f:
            writer = csv.writer(f)
            writer.writerow(COLUMNS)
            writer.writerows(rows)
        os.replace(partial, os.path.join(scenario, OUTPUT))
        return scenario, len(rows), ""
    except Exception as exc:
        return scenario, None, f"{type(exc).__name__}: {exc}"
    finally:
        if extracted:
            shutil.rmtree(extracted, ignore_errors = True)


def main(argv) -> int:
    parser = argparse.ArgumentParser(description = "Traffic-rule violations of Apollo's scenarios, by DoppelTest's oracles")
    parser.add_argument("folders", nargs = "+")
    parser.add_argument("--workers", type = int, default = os.cpu_count() or 1, help = "scenarios analysed in parallel (default: all cores)")
    parser.add_argument("--force", action = "store_true", help = "analyse again scenarios that have a scenario_violations.csv")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    # The decoder: DoppelTest's environment (.venv38) has protobuf's fast C++ implementation
    try:
        from google.protobuf.internal import api_implementation
        if api_implementation.Type() == "python":
            print("WARNING: protobuf's pure-Python implementation is in use: decoding the records is many times slower. Use DoppelTest's\n"
                  "         environment without it: env -u PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION .venv38/bin/python scripts/apollo_violations.py ...")
    except ImportError:
        pass
    print(f"{args.workers} worker(s)")

    failures = 0
    for run in runs_in(args.folders):
        if glob.glob(os.path.join(run, "Generation_*")) and not os.path.exists(os.path.join(run, "conversion_completed.json")):
            print(f"skipped  {os.path.basename(run)}: DoppelTest run not converted yet")
            continue
        jobs = [(run, s) for s in usable_scenarios(run) if args.force or not os.path.exists(os.path.join(s, OUTPUT))]
        if not jobs:
            print(f"done     {os.path.basename(run)}: every usable scenario already analysed")
            continue
        results = []
        started = time.time()
        print(f"analysing {os.path.basename(run)}: {len(jobs)} scenario(s)", flush = True)

        def progress():
            done = len(results)
            if done % 10 == 0 or done == len(jobs):
                elapsed = time.time() - started
                remaining = elapsed / done * (len(jobs) - done)
                print(f"    {done}/{len(jobs)} scenarios, {elapsed / 60:.1f} min elapsed, ~{remaining / 60:.1f} min left", flush = True)

        if args.workers <= 1:
            init_worker()
            for job in jobs:
                results.append(detect(job))
                progress()
        else:
            with ProcessPoolExecutor(max_workers = args.workers, initializer = init_worker) as pool:
                for future in as_completed([pool.submit(detect, job) for job in jobs]):
                    results.append(future.result())
                    progress()
        found = sum(n for _, n, _ in results if n)
        errors = [(s, e) for s, n, e in results if n is None]
        failures += len(errors)
        print(f"analysed {os.path.basename(run)}: {len(results) - len(errors)} scenario(s), {found} violation(s)"
              + (f", {len(errors)} failed" if errors else ""))
        for scenario, error in errors[:5]:
            print(f"    {os.path.basename(scenario)}: {error}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
