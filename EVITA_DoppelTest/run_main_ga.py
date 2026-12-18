"""
Runs DoppelTest's own search with one run's parameters; used by generate_DoppelTest_dataset.sh.

    python run_main_ga.py --output-folder <folder> [--hours <h>] [--map <map>]
    python run_main_ga.py --defaults

main_ga.py takes its settings from config.py when imported, and so do several DoppelTest modules (the Apollo runner and containers, the message broker, the oracles, the scenario classes).
This launcher sets the run's values on config before importing anything else from DoppelTest, so DoppelTest's code runs as published:
    RUN_FOR_HOUR                --hours (default: config.py's)
    HD_MAP_PATH                 data/maps/<--map>/base_map.bin (default: config.py's map)
    RuntimeConfig.RECORDS_DIR   --output-folder: main_ga.py's records (Generation_*/Scenario_*), DoppelTest's
                                summary.csv (violations) go directly into the run's folder

MAX_ADC_COUNT and SCENARIO_UPPER_LIMIT stay as in config.py: EVITA takes them from there too, on Apollo.

Apollo's infrastructure is handled as for EVITA's runs (apollo_robustness.py): fresh containers, Dreamview waited for,
containers pinned to their cores (APOLLO_CPUS), readiness before every scenario's clock. Each scenario's Apollo ids are saved next to its records (ids_map.json, see record_apollo_ids).
In the output folder: run_parameters.json (the run's values and main_ga.py's GA hyperparameters) and a copy of config.py at the start; 
main_ga.py's logbook and hall of fame (data/log.bin, data/hof.bin, which every run overwrites) and run_completed.json at the end.
"""
import os
import re
import sys
import json
import shutil
import argparse

from datetime import datetime
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import config
import apollo_robustness
# These DoppelTest modules copy from config only what this launcher never changes (USE_SIM_CONTROL_STANDALONE,
# APOLLO_ROOT, STREAM_LOGGING_LEVEL, RuntimeConfig): import here nothing that copies RUN_FOR_HOUR, HD_MAP_PATH or RECORDS_DIR
from apollo.Dreamview import Dreamview
from apollo.ApolloContainer import ApolloContainer

def apollo_map() -> str:
    """
    The map Apollo loads (the last --map_dir in its global_flagfile.txt), or "" if there is none
    """
    flagfile = os.path.join(config.APOLLO_ROOT, "modules", "common", "data", "global_flagfile.txt")

    # A flag given more than once in a gflags flag file: the last value wins
    found = ""
    try:
        with open(flagfile) as f:
            for line in f:
                line = line.strip()
                if line.startswith("--map_dir="):
                    found = os.path.basename(line.split("=", 1)[1].rstrip("/"))
    except OSError:
        pass
    return found

# DoppelTest's mut_ad_section: after five failed mutations it puts the original vehicle back ("mutation kept failing,
# dont mutate") but then does `pass` instead of `break`, so the loop never ends (a run hangs between generations, at
# 100% CPU, and never reaches its time check). The launcher fixes that one statement as the comment intends; DoppelTest's
# file is unchanged
LOOP_BUG = """            # mutation kept failing, dont mutate
            ind.add_agent(original_adc)
            pass
"""
LOOP_FIX = """            # mutation kept failing, dont mutate
            ind.add_agent(original_adc)
            break
"""


def fix_mutation_loop(main_ga_module) -> bool:
    """
    Redefine main_ga.mut_ad_section with `break` instead of the never-ending `pass` (in main_ga's own namespace); nothing
    is changed if the source is not exactly the published one. Whether it was fixed.
    """
    import inspect
    import textwrap
    try:
        source = textwrap.dedent(inspect.getsource(main_ga_module.mut_ad_section))
    except (OSError, TypeError):
        source = ""
    if source.count(LOOP_BUG) != 1:
        print("Warning: DoppelTest's mut_ad_section is not the published one: its endless-loop fix is not applied", file = sys.stderr)
        return False
    exec(compile(source.replace(LOOP_BUG, LOOP_FIX), main_ga_module.__file__, "exec"), main_ga_module.__dict__)
    return True


def record_apollo_ids(runner_module) -> None:
    """
    Save each scenario's Apollo ids next to its records (ids_map.json: {Apollo id: container}), for converting the
    records into traces: DoppelTest draws them at random for every scenario (ScenarioRunner.init_scenario) and saves them nowhere.
    Wraps init_scenario and the record saving; DoppelTest's behaviour is unchanged.
    """
    original_init = runner_module.ScenarioRunner.init_scenario
    original_save = runner_module.save_record_files_and_chromosome
    current = {}

    def init_scenario(self):
        original_init(self)
        # Readiness before the scenario's clock starts (as in EVITA's runner): every instance publishes localization
        # and planning, a late one re-initialized once; DoppelTest cannot skip a scenario, so it then proceeds as it would
        apollo_robustness.ensure_ready(self._ScenarioRunner__runners)
        current.clear()
        current.update({str(runner.nid): runner.container.container_name for runner in self._ScenarioRunner__runners})

    def save_record_files_and_chromosome(generation_name, scenario_name, ch):
        original_save(generation_name, scenario_name, ch)
        with open(os.path.join(config.RuntimeConfig.RECORDS_DIR, generation_name, scenario_name, "ids_map.json"), "w") as f:
            json.dump(current, f, indent = 2)

    runner_module.ScenarioRunner.init_scenario = init_scenario
    runner_module.save_record_files_and_chromosome = save_record_files_and_chromosome

def main(argv) -> int:
    parser = argparse.ArgumentParser(description = "Run DoppelTest's search (main_ga.py) with one run's parameters")
    parser.add_argument("--output-folder", help = "the run's folder (main_ga.py's records go inside)")
    parser.add_argument("--hours", type = float, default = None, help = "run length in hours (default: config.py's RUN_FOR_HOUR)")
    parser.add_argument("--map", default = None, help = "DoppelTest map, a folder of data/maps (default: config.py's HD_MAP_PATH)")
    parser.add_argument("--defaults", action = "store_true", help = "print config.py's run length and map, and exit")
    args = parser.parse_args(argv)

    default_map = Path(config.HD_MAP_PATH).parent.name
    if args.defaults:
        print(f"{config.RUN_FOR_HOUR} {default_map}")
        return 0
    
    if not args.output_folder:
        parser.error("--output-folder is required")

    hours = config.RUN_FOR_HOUR if args.hours is None else (int(args.hours) if float(args.hours).is_integer() else args.hours)
    map_name = args.map or default_map
    map_path = os.path.join(str(config.DT_ROOT), "data", "maps", map_name, "base_map.bin")

    if not os.path.exists(map_path):
        print(f"Error: no DoppelTest map {map_name} ({map_path})", file = sys.stderr)
        return 2
    
    loaded = apollo_map()
    
    if loaded and loaded != map_name:
        print(f"Error: Apollo loads the map {loaded} (--map_dir in its global_flagfile.txt), not {map_name}: "
              f"use MAP={loaded}, or change Apollo's map", file = sys.stderr)
        return 2

    # The run's values, before main_ga.py and DoppelTest's modules read config
    config.RUN_FOR_HOUR = hours
    config.HD_MAP_PATH = map_path
    output_folder = os.path.abspath(args.output_folder)
    config.RECORDS_DIR = output_folder
    config.RuntimeConfig.RECORDS_DIR = output_folder
    os.makedirs(output_folder, exist_ok = True)

    # main_ga.py's GA hyperparameters (constants of its main()), read from its source for the record
    with open(os.path.join(HERE, "main_ga.py")) as f:
        source = f.read()
    hyperparameters = {name: float(value) if "." in value else int(value)
                       for name, value in re.findall(r"^\s*(POP_SIZE|OFF_SIZE|CXPB|MUTPB)\s*=\s*([0-9.]+)", source, re.M)}

    started = datetime.now()
    with open(os.path.join(output_folder, "run_parameters.json"), "w") as f:
        json.dump({"run_for_hour": hours, "map": map_name, "hd_map_path": map_path, "apollo_root": config.APOLLO_ROOT,
                   "max_adc_count": config.MAX_ADC_COUNT, "max_pd_count": config.MAX_PD_COUNT,
                   "scenario_upper_limit": config.SCENARIO_UPPER_LIMIT, "ga": hyperparameters,
                   "python": sys.version.split()[0], "started": started.isoformat(timespec = "seconds")}, f, indent = 2)
    shutil.copy2(os.path.join(HERE, "config.py"), os.path.join(output_folder, "config.py"))

    # Infrastructure, as for EVITA's runs: fresh containers, Dreamview waited for, each container
    # pinned to its cores (APOLLO_CPUS) when DoppelTest creates it
    apollo_robustness.remove_containers(config.MAX_ADC_COUNT)
    apollo_robustness.wait_for_dreamview(Dreamview)

    apollo_cpus = os.environ.get("APOLLO_CPUS", "")
    if apollo_cpus:
        original_start_instance = ApolloContainer.start_instance

        def start_instance(self, *args, **kwargs):
            result = original_start_instance(self, *args, **kwargs)
            apollo_robustness.pin_container(apollo_cpus, config.MAX_ADC_COUNT, self.container_name)
            return result
        
        ApolloContainer.start_instance = start_instance

    from framework.scenario import ScenarioRunner as runner_module
    record_apollo_ids(runner_module)

    import main_ga
    fix_mutation_loop(main_ga)
    main_ga.main()

    # main_ga.py writes its logbook and hall of fame to data/ (overwritten by every run): keep this run's
    for name in ("log.bin", "hof.bin"):
        source = os.path.join(HERE, "data", name)
        if os.path.exists(source):
            shutil.copy2(source, os.path.join(output_folder, name))
    with open(os.path.join(output_folder, "run_completed.json"), "w") as f:
        json.dump({"started": started.isoformat(timespec = "seconds"), "finished": datetime.now().isoformat(timespec = "seconds")}, f, indent = 2)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
