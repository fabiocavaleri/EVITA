"""
Keep every Apollo record file, compressed: about 10 times smaller (xz, lossless), so that the records of a whole
experiment fit on the machine. Only completed runs are touched, so it can run while the next repetition runs.

    python scripts/compress_records.py <folder> [<folder> ...] [--workers N] [--decompress] [--dry-run]

Every folder is searched for run folders:
- EVITA's runs (all generators, Apollo): a completed run has performance.csv; each scenario's records/ folder (also in
  debug/ and failed_attempt_<k>/) becomes records.tar.xz next to it;
- DoppelTest's runs (run_main_ga.py): a completed run has run_completed.json, and is compressed only once converted
  (conversion_completed.json: scripts/convert_doppeltest_runs.py reads the raw records); each scenario's record files
  (Generation_*/Scenario_*/*ROUTE_*) become records.tar.xz in that scenario's folder (c.json and ids_map.json stay).
Each archive is checked (it is read back, every file's name and size compared) before the originals are deleted.
--decompress restores the original files (e.g. to convert a DoppelTest run again). Run it pinned to the framework's own
cores, e.g. `taskset -c 0-1 python scripts/compress_records.py results/Main-Experiment/Apollo --workers 1`, so that it does not
slow Apollo's containers.
"""
import argparse
import glob
import os
import re
import shutil
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor, as_completed

ARCHIVE = "records.tar.xz"
PRESET = 1                                       # xz -1: about 10x on Apollo's records, fast
DOPPELTEST_RECORD = re.compile(r"ROUTE_\d+\.Scenario_\d+(\.\d+)?$")


def evita_units(run):
    """
    (folder holding the archive, files to archive with their names in it) for each scenario of an EVITA run
    """
    units = []
    for records in glob.glob(os.path.join(run, "**", "records"), recursive = True):
        if os.path.isdir(records):
            files = [p for p in glob.glob(os.path.join(records, "**", "*"), recursive = True) if os.path.isfile(p)]
            if files:
                parent = os.path.dirname(records)
                units.append((parent, [(p, os.path.relpath(p, parent)) for p in files], [records]))
    return units


def doppeltest_units(run):
    units = []
    for scenario in glob.glob(os.path.join(run, "Generation_*", "Scenario_*")):
        files = [p for p in glob.glob(os.path.join(scenario, "*")) if os.path.isfile(p) and DOPPELTEST_RECORD.search(os.path.basename(p))]
        if files:
            units.append((scenario, [(p, os.path.basename(p)) for p in files], files))
    return units


def runs_in(folders):
    """
    (run folder, kind, reason it is skipped or "") for every run folder found
    """
    found = {}
    for folder in folders:
        for marker in glob.glob(os.path.join(os.path.abspath(folder), "**", "performance.csv"), recursive = True) + \
                      glob.glob(os.path.join(os.path.abspath(folder), "**", "run_parameters.json"), recursive = True):
            run = os.path.dirname(marker)
            if "/debug/" in run or "/_incomplete/" in run:
                continue
            if glob.glob(os.path.join(run, "Generation_*")):
                if not os.path.exists(os.path.join(run, "run_completed.json")):
                    found[run] = ("doppeltest", "still running or interrupted (no run_completed.json)")
                elif not os.path.exists(os.path.join(run, "conversion_completed.json")):
                    found[run] = ("doppeltest", "not converted yet (convert_doppeltest_runs.py reads the raw records)")
                else:
                    found[run] = ("doppeltest", "")
            elif os.path.exists(os.path.join(run, "performance.csv")):
                found[run] = ("evita", "")
    return sorted((run, kind, reason) for run, (kind, reason) in found.items())


def compress_unit(unit):
    """
    Archive the files, check the archive (names and sizes read back), then delete the originals; (bytes before, after)
    """
    parent, files, originals = unit
    archive = os.path.join(parent, ARCHIVE)
    if os.path.exists(archive):
        return 0, 0
    partial = archive + ".partial"
    with tarfile.open(partial, "w:xz", preset = PRESET) as tar:
        for path, name in files:
            tar.add(path, arcname = name)
    expected = {name: os.path.getsize(path) for path, name in files}
    with tarfile.open(partial, "r:xz") as tar:
        stored = {member.name: member.size for member in tar.getmembers() if member.isfile()}
        for member in tar.getmembers():                  # read every byte back (integrity of the xz stream)
            if member.isfile():
                with tar.extractfile(member) as data:
                    while data.read(1 << 20):
                        pass
    if stored != expected:
        os.remove(partial)
        raise RuntimeError(f"archive check failed in {parent}")
    os.replace(partial, archive)
    for original in originals:
        if os.path.isdir(original):
            shutil.rmtree(original)
        else:
            os.remove(original)
    return sum(expected.values()), os.path.getsize(archive)


def decompress_archive(archive):
    with tarfile.open(archive, "r:xz") as tar:
        tar.extractall(os.path.dirname(archive))
    size = os.path.getsize(archive)
    os.remove(archive)
    return size


def main(argv) -> int:
    parser = argparse.ArgumentParser(description = "Compress (or restore) the Apollo record files of completed runs")
    parser.add_argument("folders", nargs = "+")
    parser.add_argument("--workers", type = int, default = 1, help = "scenarios compressed in parallel (default 1)")
    parser.add_argument("--decompress", action = "store_true", help = "restore the original record files")
    parser.add_argument("--dry-run", action = "store_true", help = "only list what would be done")
    args = parser.parse_args(argv)

    if args.decompress:
        archives = sorted({a for folder in args.folders for a in glob.glob(os.path.join(os.path.abspath(folder), "**", ARCHIVE), recursive = True)})
        print(f"{len(archives)} archive(s) to restore")
        if not args.dry_run:
            for archive in archives:
                decompress_archive(archive)
        return 0

    total_before = total_after = 0
    for run, kind, reason in runs_in(args.folders):
        name = os.path.basename(run)
        if reason:
            print(f"skipped  {name}: {reason}")
            continue
        units = evita_units(run) if kind == "evita" else doppeltest_units(run)
        if not units:
            print(f"done     {name}: no uncompressed records")
            continue
        if args.dry_run:
            size = sum(os.path.getsize(p) for _, files, _ in units for p, _ in files)
            print(f"would    {name}: {len(units)} scenario(s), {size / 1e9:.1f} GB of records")
            continue
        before = after = 0
        if args.workers <= 1:
            results = [compress_unit(unit) for unit in units]
        else:
            with ProcessPoolExecutor(max_workers = args.workers) as pool:
                results = [future.result() for future in as_completed([pool.submit(compress_unit, unit) for unit in units])]
        for b, a in results:
            before += b; after += a
        total_before += before; total_after += after
        print(f"compressed {name}: {len(units)} scenario(s), {before / 1e9:.2f} GB -> {after / 1e9:.2f} GB")
    if total_before:
        print(f"total: {total_before / 1e9:.2f} GB -> {total_after / 1e9:.2f} GB ({total_before / max(total_after, 1):.1f}x)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
