# EVITA (EVolutionary Interaction Testing Approach)

This repository contains the replication package for the paper *Automatic Testing of Interacting Autonomous Vehicles*.
We introduce EVITA (EVolutionary Interaction Testing Approach): a scenario-generation approach to automatically generate critical testing scenarios triggering interactions among multiple autonomous vehicles in highway, suburban, and urban traffic.

[![ArXiv Paper](https://img.shields.io/badge/ArXiv-Paper-red?logo=arXiv&logoColor=red)](https://doi.org/10.48550/arXiv.2607.12452)
[![Frenetix Motion Planner](https://img.shields.io/badge/Frenetix-2024.3-blue?logo=github)](https://github.com/TUM-AVS/Frenetix-Motion-Planner/)
[![Baidu Apollo](https://img.shields.io/badge/BaiduApollo-7.0-green?logo=github)](https://github.com/ApolloAuto/apollo)
[![DoppelTest](https://img.shields.io/badge/DoppelTest-Replication_Package-purple?logo=zenodo)](https://zenodo.org/records/7657587)
![Python 3.10](https://img.shields.io/badge/Python-3.10-orange?logo=python)
![Python 3.8](https://img.shields.io/badge/Python-3.8-yellow?logo=python)

# What is included

- `evita`: The EVITA framework.
- `Frenetix-Motion-Planner`: EVITA's fork of the Frenetix motion planner
  ([fabiocavaleri/EVITA-Frenetix-Motion-Planner](https://github.com/fabiocavaleri/EVITA-Frenetix-Motion-Planner)).
- `EVITA_DoppelTest`: DoppelTest extended for EVITA
- `DoppelTest`: The original version of the DoppelTest framework, for reference.
- `base-scenarios`: The CommonRoad maps of the FrenetiX experiments.
- `scripts`: The replication scripts, the analysis and plotting scripts, the scripts of the paper's additional analyses.
- `final_results`: The results of all the experiments presented in the paper

# Requirements

- Ubuntu (the paper was developed on Ubuntu 25.04), Python 3.10 (3.10.14 in the paper).
- For the Apollo experiments: Docker and Baidu Apollo 7.0 as distributed by DoppelTest (see [Baidu Apollo](#baidu-apollo)).
- Only for DoppelTest's own baseline on Apollo: Python 3.8 (3.8.10 in the paper).
- The system libraries OpenCV needs (`libgl1`, `libglib2.0-0`): `setup.sh` checks them and installs the missing ones.

# Setup

From the repository root:

```bash
bash setup.sh                                  # EVITA
bash setup.sh --with-doppeltest-baseline       # EVITA, and DoppelTest's own baseline
```

The project uses two Python environments, each with one role:

| Environment | Python | Used for |
|---|---|---|
| `.venv310` | 3.10 | EVITA: every generator, FrenetiX and Apollo (the Apollo runner runs with EVITA's Python) |
| `.venv38` | 3.8 | only DoppelTest's own baseline (`EVITA_DoppelTest/main_ga.py`), with DoppelTest's pinned requirements, so that it runs as published |

`setup.sh`:
- checks the system libraries OpenCV needs and installs the missing ones;
- with `--with-doppeltest-baseline`: creates `.venv38` with DoppelTest's requirements;
- creates `.venv310` with EVITA's requirements, including the Apollo runner's packages
- installs `Frenetix-Motion-Planner` from EVITA's fork, at the latest commit of its `main` branch, and prints that
  commit: record it with your results;
- verifies the environment by importing OpenCV, FrenetiX's prediction, and EVITA's FrenetiX and Apollo executors.

## Baidu Apollo

Follow the Apollo setup instructions from the DoppelTest replication package:

1. Download the DoppelTest version of Apollo 7.0 from https://doi.org/10.5281/zenodo.7622089

2. In the Baidu Apollo root directory, create the folders `data`, `data/log`, `data/bag`, and `data/core` with `mkdir data data/log data/bag data/core`

> This step is necessary for DoppelTest running on the host machine to delete Apollo's log files. Our framework restarts modules being tested after every scenario, which creates a large number of unnecessary log files.

3. At the root directory of Baidu Apollo, start up Apollo container via `./docker/scripts/dev_start.sh -l`

4. Find the name of the container via `docker ps -a`

5. Enter the container in root mode with `docker exec -it apollo_dev_your_name /bin/bash`

> Remember to replace `apollo_dev_your_name` with the container's actual name

6. In the container, build Apollo via `./apollo.sh build`

Then configure `EVITA_DoppelTest/config.py`:

- `APOLLO_ROOT`: path to the root directory of Apollo 7.0.
- `DT_ROOT`: path to the `EVITA_DoppelTest` folder.
- `HD_MAP_PATH`: the HD map Apollo runs (default: `data/maps/borregas_ave/base_map.bin`).
- `SCENARIO_UPPER_LIMIT` (scenario length, seconds) and `MAX_ADC_COUNT` (vehicles per scenario): EVITA takes both
  from here when it runs on Apollo.

EVITA starts Apollo's containers itself at the beginning of every run (with `apollo_runner_startup.py`): one
container per vehicle, `apollo_dev_ROUTE_0` to `apollo_dev_ROUTE_<MAX_ADC_COUNT - 1>`. Containers left by an earlier
run are removed first, so every run starts with fresh containers.

### Apollo's infrastructure (both EVITA's runs and DoppelTest's baseline)

`EVITA_DoppelTest/apollo_robustness.py` handles Apollo's containers the same way for EVITA and for DoppelTest, without
changing any scenario, search, or DoppelTest's code:

- Fresh containers for every run, and Dreamview waited for at start-up (up to `EVITA_APOLLO_DREAMVIEW_WAIT`, 60 s);
- Before every scenario's clock starts, every Apollo instance must publish localization and planning (up to `EVITA_APOLLO_READINESS_TIMEOUT`, 60 s; a late instance is re-initialized once);
- `APOLLO_CPUS=<cpu-list>` splits the cores among Apollo's containers, each pinned to its share; use cores disjoint from `CPUS`;
- EVITA's runs restart the containers before retrying a failed scenario and every 50 runs (`EVITA_APOLLO_RESTART_EVERY`, 0 to disable); the restarts count against the time budget, as DoppelTest's wall-clock budget counts everything (task `simulation.apollo_maintenance` in `task_times.csv`); references in `apollo_robustness.py`;
- A failed attempt keeps the tails of Apollo's logs in its `apollo_logs/` folder.

### Maps

EVITA works on CommonRoad maps. For Apollo, each DoppelTest HD map has a CommonRoad conversion in `EVITA_DoppelTest/data/converted_maps/<map>/<map>.xml`.
On Apollo, **the converted map given to EVITA must be the conversion of the HD map in `HD_MAP_PATH`**; EVITA checks this at start-up.
To convert the maps again (every map in `data/maps`):

```bash
source .venv310/bin/activate
cd EVITA_DoppelTest/data
python map_converter.py
```

# Smoke Test

Activate EVITA's environment, from the root of the project:

```bash
source .venv310/bin/activate
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python   # needed by the Apollo side (DoppelTest's message modules)
```

Check EVITA's command line:

```bash
(.venv310) evita --help
```

```bash
Usage: evita [OPTIONS] COMMAND [ARGS]...

Options:
  -d, --debug
  --output-folder-name TEXT
  --help

Commands:
  run
```

For FrenetiX, a short run of any generator executes scenarios and writes the run's report, e.g. six minutes of EVITA:

```bash
HOURS=0.1 bash scripts/EVITA_replication_custom.sh 1 1 base-scenarios/showcase-scenario.xml
```

For Apollo, a short run of any generator (e.g. `HOURS=0.33 SIMULATOR=apollo bash scripts/Random_replication_custom.sh 1 1 EVITA_DoppelTest/data/converted_maps/borregas_ave/borregas_ave.xml`) starts the containers, executes scenarios and writes the run's report.

# Running the experiments

All of EVITA's generators run from the root of the project in `.venv310`, with either simulator:

- `--simulator frenetix` (default): the maps in `base-scenarios/`.
- `--simulator apollo`: the converted map of Apollo's HD map (see [Maps](#maps)); also export `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`.

> Note: add `--force-max-duration N` to limit each scenario to N steps (useful for debugging).

## Replication scripts

`scripts/` has one replication script per generator; each runs repetitions on one or more maps and writes every run's
results and log:

| Script | Generator | Results |
|---|---|---|
| `EVITA_replication_custom.sh` | EVITA | `results/Main-Experiment/<simulator folder>/EVITA/` |
| `Random_replication_custom.sh` | Random | `results/Main-Experiment/<simulator folder>/Random/` |
| `TIAV_replication_custom.sh` | (1+1) EA, MaxDanger | `results/Main-Experiment/<simulator folder>/TIAV/` |
| `MaxInteractions_replication_custom.sh` | (1+1) EA, MaxInteractions | `results/Main-Experiment/<simulator folder>/MaxInteractions/` |
| `DoppelTest_replication_custom.sh` | DoppelTest's generator, FrenetiX only | `results/Main-Experiment/DoppelTest/` |

```bash
[HOURS=<hours>] [CPUS=<cpu-list>] [APOLLO_CPUS=<cpu-list>] [SIMULATOR=frenetix|apollo] [DELETE_RECORDS=1 | COMPRESS_RECORDS=1] \
    bash scripts/<Generator>_replication_custom.sh <start_repetition> <number_of_repetitions> <map_path1> [map_path2 ...]
```

- `HOURS`: Duration of each run (default 3; decimals allowed, e.g. `HOURS=0.33` for 20 minutes).
- `CPUS`: Pins every run to the given cores (e.g. `CPUS=0-1`).
- `SIMULATOR`: `frenetix` (default) or `apollo`.
- `DELETE_RECORDS=1` (Apollo only): Deletes each scenario's `.record` files once its trace is written.
- `COMPRESS_RECORDS=1` (Apollo only; not with `DELETE_RECORDS`): Keeps every record, compressed, after each successful run.
- `TH_ED=<m>` (EVITA only): Trajectory-difference threshold Th_ED in metres (default 2.5), for the sensitivity analysis; the runs are stored apart, under `EVITA_ThED_<m>`.
- `N_BINS=<n>` (EVITA only): Resolution of the interaction map (default 10; use even values), for the sensitivity analysis; the runs are stored apart, under `EVITA_NBINS_<n>`.

A repetition whose completed run already exists (same hours, map and repetition) is skipped, and an interrupted one is moved to `_incomplete/` and repeated: a script can be restarted safely.
To rerun experiments from scratch, move their results folder aside first.

```bash
CPUS=0-1 bash scripts/TIAV_replication_custom.sh 1 10 base-scenarios/CHN_Cho-2_2_I-1-1.cr.xml       # terminal 1
CPUS=2-3 bash scripts/TIAV_replication_custom.sh 1 10 base-scenarios/DEU_Cologne-79_2_I-1.cr.xml    # terminal 2
CPUS=4-5 bash scripts/TIAV_replication_custom.sh 1 10 base-scenarios/USA_US101-15_2_T-1.xml         # terminal 3
CPUS=6-7 bash scripts/TIAV_replication_custom.sh 1 10 base-scenarios/USA_US101-23_1_T-1.xml         # terminal 4
CPUS=8-9 bash scripts/TIAV_replication_custom.sh 1 10 base-scenarios/USA_US101-9_1_T-1.xml          # terminal 5
```

## Reproducing the paper's experiments

All runs use 10 repetitions.
FrenetiX runs last 3 hours on the five maps of `base-scenarios/` (except for
`showcase-scenario.xml`).
Apollo runs last 24 hours on `EVITA_DoppelTest/data/converted_maps/borregas_ave/borregas_ave.xml`.

| Experiment (paper section) | How to run it |
|---|---|
| Main experiments, FrenetiX (RQ1–RQ5) | `EVITA_`, `TIAV_`, `Random_` and `DoppelTest_replication_custom.sh`, `1 10 <map>` for each map |
| Main experiments, Apollo (RQ1–RQ5) | `HOURS=24 SIMULATOR=apollo` with `EVITA_`, `TIAV_` and `Random_replication_custom.sh`; DoppelTest with `EVITA_DoppelTest/generate_DoppelTest_dataset.sh` |
| Th_ED sensitivity (RQ6) | `TH_ED=1.25` and `TH_ED=5.0 bash scripts/EVITA_replication_custom.sh 1 10 base-scenarios/USA_US101-15_2_T-1.xml` |
| n_bins sensitivity (RQ7) | `N_BINS=6` and `N_BINS=20 bash scripts/EVITA_replication_custom.sh 1 10 base-scenarios/USA_US101-15_2_T-1.xml` |
| Objectives ablation (RQ8) | EVITA with a subset of its objectives, 3 hours, on `USA_US101-15_2_T-1.xml` (FrenetiX) and `borregas_ave.xml` (Apollo) |
| Calibration of Th_ED and safety_distance (Section 3.3) | `scripts/calibrate_threshold.py` and `scripts/calibration_figures.py` |
| Robustness of the interaction detection (RQ6) | `scripts/false_positive_analysis.py` |
| Behavioral patterns and criticality (RQ7) | `scripts/interactions_extraction.py` |

**Objectives ablation.** The four configurations are (a) all three objectives (EVITA as is), (b) interaction count and
diversity, (c) interaction count only, and (d) diversity only. For (b)–(d), edit `evita/generators/NSGAIIproblem.py`
before running `EVITA_replication_custom.sh`:

| Configuration | `n_obj` (line 51) | Return value of the objectives (line 332) |
|---|---|---|
| (b) `TotalInts-UniqueInts` | 2 | `[-fitness_num_interactions, -min_dist]` |
| (c) `TotalInts` | 1 | `[-fitness_num_interactions]` |
| (d) `UniqueInts` | 1 | `[-min_dist]` |

Invalid scenarios must receive as many worst values as objectives (`self.worst_fitness`, line 53).

## Generators

### Random Generation

It generates random scenarios as follows:
- Pick a number between min and max AV, N.
- Add N random AVs to the scenario, validate the scenario.
- If the scenario is valid execute it, otherwise, try again adding N random AVs.
- If after 1000 iterations, no scenario with N AVs can be found. Decrease N and repeat.

```bash
(.venv310) evita run --scenario-generator-path . \
--scenario-generator-module evita.generators.random_generator \
--scenario-generator-class RandomScenarioGenerator \
--driving-agent-name frenetix \
--time-budget 3600 \
--map-file base-scenarios/showcase-scenario.xml
```

`--time-budget` is in seconds.
On Apollo: `--driving-agent-name apollo --simulator apollo` and the converted map, e.g.
`--map-file EVITA_DoppelTest/data/converted_maps/borregas_ave/borregas_ave.xml`.

### 1+1 EA

This is a simple Single Objective generator. It takes the fitness function to maximize as input.

```bash
(.venv310) evita run --scenario-generator-path . \
--scenario-generator-module evita.generators.basic_generator \
--scenario-generator-class EAOnePlusOneGenerator_MaxDanger \
--driving-agent-name frenetix \
--time-budget 3600 \
--map-file base-scenarios/showcase-scenario.xml
```

```bash
(.venv310) evita run --scenario-generator-path . \
--scenario-generator-module evita.generators.basic_generator \
--scenario-generator-class EAOnePlusOneGenerator_MaxInteractions \
--driving-agent-name frenetix \
--time-budget 3600 \
--map-file base-scenarios/showcase-scenario.xml
```

### EVITA

EVITA runs on pymoo and has its own entry point; `--time-budget` is in minutes:

```bash
(.venv310) python -m evita.generators.nsgaII_search_no_generator --population-size 10 --time-budget 180 \
    --scenario-seed-file base-scenarios/showcase-scenario.xml [--simulator apollo] [--seed N] [--threshold M] [--n-bins N]
```

The defaults are the paper's calibrated values: `--threshold` (Th_ED) 2.5 m and `--n-bins` 10 (FrenetiX only; on
Apollo, interactions come from the planner's decisions and Th_ED plays no role).

### DoppelTest + Frenetix

Please refer to the ICSE 2023 paper for the description of the algorithm.

> Note: We had to adapt the original implementation that was tightly integrated with Apollo to fit our execution environment

```bash
(.venv310) evita run --scenario-generator-path . \
--scenario-generator-module evita.generators.doppeltest_generator \
--scenario-generator-class DoppelTestScenarioGenerator \
--driving-agent-name frenetix \
--time-budget 3600 \
--map-file base-scenarios/showcase-scenario.xml
```

This generator runs on FrenetiX only; on Apollo, the DoppelTest baseline is DoppelTest itself (next section).

## DoppelTest + Baidu Apollo (the DoppelTest baseline)

DoppelTest's own search (`main_ga.py`), as published, in its own environment (`bash setup.sh --with-doppeltest-baseline`).
`generate_DoppelTest_dataset.sh` runs repetitions of it, like the replication scripts:

```bash
source .venv38/bin/activate
[HOURS=<hours>] [MAP=<map>] bash EVITA_DoppelTest/generate_DoppelTest_dataset.sh <start_repetition> <number_of_repetitions>
```

- `HOURS`: Duration of each run (default: `RUN_FOR_HOUR` in `config.py`; decimals allowed).
- `MAP`: DoppelTest's map, a folder of `EVITA_DoppelTest/data/maps` (default: the map of `HD_MAP_PATH`). It must be the
  map Apollo loads (`--map_dir` in Apollo's `modules/common/data/global_flagfile.txt`): checked before every run.
- `MAX_ADC_COUNT` and `SCENARIO_UPPER_LIMIT` stay as in `config.py` (EVITA takes them from there too, on Apollo).
- After each successful run, with all cores and EVITA's environment, the run is converted for EVITA's analysis
  (`scripts/convert_doppeltest_runs.py`, below; `CONVERT=0` skips it) and its records are compressed
  (`scripts/compress_records.py`; `COMPRESS_RECORDS=0` skips it; only converted runs are compressed).
- `MAX_PD_COUNT = 0` in `config.py`: no pedestrians, as in EVITA's scenarios (DoppelTest's original setting is 5).

Each repetition gets `results/Main-Experiment/Apollo/DoppelTest/<map>/DoppelTest_RUN_FOR_<h>_HOURS_SCENARIO_MAP_<map>_REPETITION_<k>_<time>/`
(DoppelTest's records, `Generation_*/Scenario_*`, and `summary.csv`; `run_parameters.json` with the GA's
hyperparameters; a copy of `config.py`; main_ga.py's `log.bin` and `hof.bin`; `run_completed.json`) and its log in `logs/Main-Experiment/Apollo/DoppelTest/<map>/`. Completed repetitions are skipped
and interrupted ones repeated, as in the replication scripts. The script runs DoppelTest through
`EVITA_DoppelTest/run_main_ga.py`, which sets the run's values on `config` before DoppelTest's modules are imported.

### Converting DoppelTest's runs for EVITA's analysis

DoppelTest's runs keep DoppelTest's own output (records and scenario JSON in `Generation_*/Scenario_*/`).
`scripts/convert_doppeltest_runs.py` converts every scenario into EVITA's format, in the run folder itself, with the
same rules as EVITA's runs on Apollo:

```bash
source .venv310/bin/activate
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
python scripts/convert_doppeltest_runs.py results [--workers N] [--force]     # any folder: only DoppelTest's runs are converted
```

- each scenario gets an id (`00001`, ...; `doppeltest_scenarios.csv` maps it to its generation and scenario), a trace
  from its records, and its CommonRoad scenario rebuilt from DoppelTest's JSON;
- DoppelTest ran as published, so EVITA's validation rules are not applied: a scenario is discarded only if its
  conversion fails (no or unreadable records, a JSON that cannot be rebuilt on the map, a failed evaluation); its
  folder goes to `debug/<id>/` with `reason.txt`;
- every other scenario is evaluated with EVITA's evaluator (`<id>/logs/simulation.db`); EVITA's health check (a
  vehicle that did not run, lost its planning, or never moved) is recorded for information only, in `<id>/health.txt`
  and the run's `doppeltest_health.csv`; the run gets `scenario_outcomes.csv`, `performance.csv`, `metadata.csv` and the report;
- DoppelTest's Apollo ids (random per scenario) come from the `ids_map.json` that `run_main_ga.py` saves, or are
  recovered from the obstacles the vehicles perceived (for runs made before);
- converted runs are skipped unless `--force`;
- `--workers N` converts N scenarios at a time (separate processes; each needs memory for one trace); the results do not depend on N.

`scripts/analysis.sh results/Main-Experiment/Apollo <analysis|plot|both>` then analyses DoppelTest next to EVITA's
generators, and `scripts/scenario_outcomes_analysis.py` counts its scenarios by outcome.

# Outputs

Every run folder contains, besides the scenario folders:

- the report: `behavior.csv`, the interaction and collision maps (`*.npy`), `requirements_violations.csv`;
- `metadata.csv` (generator, map, budget, simulator), `performance.csv`;
- `task_times.csv`, `task_times_per_scenario.csv`: the time spent in each task (Apollo's phases included);
- `scenario_outcomes.csv`: one row per generated scenario (executed, valid, and why not).

# Analysis

## Traffic-rule violations (Apollo)

Stop-sign, traffic-light and speeding violations are detected with DoppelTest's own oracles (`StopSignOracle`,
`TrafficSignalOracle`, `SpeedingOracle`), the same way for every framework, from each usable scenario's records (raw or
compressed). The launchers do it after each successful Apollo run (before compression; `DETECT_VIOLATIONS=0` skips
it); by hand, in DoppelTest's environment:

```bash
env -u PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION .venv38/bin/python scripts/apollo_violations.py results/Main-Experiment/Apollo --workers 8
```

Each scenario gets `scenario_violations.csv` (vehicle, kind, DoppelTest's oracle, sign/signal/lane, time, details);
`scripts/analysis.py` counts them (`experiments_analysis/scenario_violations.json`) for the violations plots.

## Scenario outcomes

Counts of the runs' scenarios by outcome (usable, refused by validation, skipped, non-interesting, simulator failure,
with their causes), per generator and simulator:

```bash
(.venv310) python scripts/scenario_outcomes_analysis.py results/Main-Experiment [--out summary.csv]
```

## Aggregate Experiments Results

```bash
(.venv310) python scripts/analysis.py <experiments_folder_path> [<max_workers>]
```

`scripts/analysis.sh <experiments_folder_path> <analysis|plot|both> [max_workers]` runs the aggregation and the plots together.

## Generate Comparison Plots

```bash
(.venv310) python scripts/generate_plots.py --experiments <folder> [<folder> ...] --labels <label> [<label> ...] --output <output_folder>
```

## Calibration of the interaction detection (Section 3.3)

```bash
(.venv310) python scripts/calibrate_threshold.py generate --maps <map files> --singles-per-map 100 --seed 1 --output calibration/
(.venv310) python scripts/calibrate_threshold.py execute  --input calibration/ --workers 6
(.venv310) python scripts/calibrate_threshold.py analyze  --input calibration/ [--percentiles 90 95 99]
(.venv310) python scripts/calibration_figures.py calibration/ [--th-ed 2.5] [--d-safe 12.5]
```

`calibrate_threshold.py` runs each AV of multi-AV scenarios also alone, and compares their replanning;
`calibration_figures.py` draws the paper's two calibration figures and prints the numbers the paper quotes.

## Interactions and false positives (RQ6, RQ7)

- `scripts/false_positive_analysis.py` (`sample`, `execute`, `analyze`): reruns sampled scenarios without the vehicles
  each interaction is attributed to, and with the AV alone, to estimate precision, confirmed attribution and recall of
  the interaction detection.
- `scripts/interactions_extraction.py` (`extract`, `criticality`, `maneuvers`): the interaction maps of collision and
  non-collision scenarios per number of vehicles, and the planned trajectories behind each interaction map cell.

## Apollo tools

- `scripts/apollo_evaluate.py --traces <folder> --map <converted map.xml> --out <run folder>`: evaluates Apollo traces
  again (e.g. after a change of the evaluator) and writes the report, without running Apollo.
- `scripts/apollo_check.py trace|convert|spec`: inspects a trace, converts it into the executed scenario, or builds a
  scenario's DoppelTest JSON.