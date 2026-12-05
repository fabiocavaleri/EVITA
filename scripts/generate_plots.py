import os
import json
import argparse
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm
from collections import Counter
from itertools import combinations
from statistics import mean, median
from scipy.stats import mannwhitneyu

import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from evita.config import ScenarioGeneratorConfig
from evita.data_analysis import get_interaction_map_bins
from commonroad.visualization.icons import get_obstacle_icon_patch
from commonroad.scenario.obstacle import ObstacleType

from evita.data_analysis import compute_effect_size

N_BINS = ScenarioGeneratorConfig().n_bins

# Colour of each framework, shared by all plots
FRAMEWORK_COLORS = {}
 
def set_framework_colors(labels: list) -> None:
    """
    Assign a fixed colour to each framework, in the order of the given labels
    """
    cmap = plt.get_cmap("tab10")
    FRAMEWORK_COLORS.clear()
    FRAMEWORK_COLORS.update({label: cmap(i % 10) for i, label in enumerate(labels)})
 
def framework_palette(frameworks) -> dict:
    """
    Palette for the given frameworks, using the shared colours (frameworks not yet assigned get the next tab10 colour)
    """
    cmap = plt.get_cmap("tab10")
    return {framework: FRAMEWORK_COLORS.get(framework, cmap((len(FRAMEWORK_COLORS) + i) % 10)) for i, framework in enumerate(frameworks)}

MAP_NAMES_MAPPING = {
    "borregas_ave": "Borregas Ave",
    "CHN_Cho-2_2_I-1-1": "Cho",
    "DEU_Cologne-79_2_I-1": "Cologne",
    "USA_US101-23_1_T-1": "US101-23",
    "USA_US101-15_2_T-1": "US101-15",
    "USA_US101-9_1_T-1": "US101-9"
}

def compute_p_value(data_1: list, data_2: list) -> float:
    """
    Computes the p-value of the two-sided Mann-Whitney U test between two samples.
    Returns None if the test cannot be computed (e.g., identical or degenerate samples).
    """
    try:
        _, p_value = mannwhitneyu(data_1, data_2, alternative = "two-sided")
        return round(float(p_value), 3)
    except ValueError:
        return None

def plot_interaction_map(interaction_map, long_bins, lat_bins, plot_title: str = "Interaction Effects Map"):
    """
    Plots the interaction map
    """
    # Initialize scenario configuration object
    config = ScenarioGeneratorConfig()

    # Rows of the map are longitudinal cells: transpose, so that x = longitudinal and y = lateral
    data = np.asarray(interaction_map, dtype = float).T
 
    # Empty cells are drawn white
    data[data == 0] = np.nan

    # Initialize the figure and axis
    fig, ax = plt.subplots(figsize = (4.5, 4.5))

    # Get the colormap and set the under and bad colors
    colMap = cm.inferno_r.copy()
    colMap.set_bad(color = 'white')

    # Set the color normalization to logarithmic scale, with a minimum value of 1 and a maximum value based on the data
    if np.any(np.isfinite(data)):
        max_count = np.nanmax(data)
    else:
        max_count = 1
    
    # Create a logarithmic normalization for the color scale
    image = ax.imshow(data, cmap = colMap, norm = LogNorm(vmin = 1, vmax = max(1, max_count)))
    # fig.colorbar(image, ax = ax, label = "# interactions", shrink = 0.8)

    # Show all ticks and label them with the respective list entries.
    ax.set_xticks(np.arange(len(long_bins)) + 0.5, labels = [f"{v:.2f}" for v in long_bins])
    ax.set_yticks(np.arange(len(lat_bins)) + 0.5, labels = [f"{v:.2f}" for v in lat_bins])

    # Let the horizontal axes labeling appear on top.
    ax.tick_params(top = True, bottom = False, labeltop = True, labelbottom = False, labelsize = 6)

    # Rotate the tick labels and set their alignment.
    plt.setp(ax.get_xticklabels(), rotation = -30, ha = "right", rotation_mode = "anchor")

    # Axis titles
    ax.set_xlabel("Longitudinal change [m]", fontsize = 7)
    ax.set_ylabel("Lateral change [m]", fontsize = 7)
    ax.xaxis.set_label_position("top")
 
    # Draw white lines between cells
    ax.spines[:].set_visible(False)

    for x in np.arange(data.shape[1] + 1) - 0.5:
        ax.axvline(x, color = "w", linewidth = 3, clip_on = False)
    for y in np.arange(data.shape[0] + 1) - 0.5:
        ax.axhline(y, color = "w", linewidth = 3, clip_on = False)
 
    # Set plot title
    ax.set_title(plot_title)
 
    # Vehicle icon on the "no change" cell (the middle one), with its size converted from metres to cells
    center_x = (data.shape[1] - 1) / 2
    center_y = (data.shape[0] - 1) / 2
    long_cell_size = np.diff(long_bins).mean()   # metres per longitudinal cell
    lat_cell_size = np.diff(lat_bins).mean()     # metres per lateral cell
 
    icon_patch_list = get_obstacle_icon_patch(ObstacleType.CAR,
        center_x,
        center_y,
        0.0,
        config.length * 0.5 / long_cell_size,
        config.width * 0.5 / lat_cell_size,
        zorder = 10,                              # above the cells and the white lines
        vehicle_color = (1, 1, 1, 0.6),
        edgecolor = "black",
        lw = 0.5)
 
    patch_col = mpl.collections.PatchCollection(icon_patch_list, match_original = True)
    patch_col.set_zorder(10) # the collection's own z-order decides what is drawn on top
    patch_col.set_alpha(0.7) # set the alpha for the whole collection
    ax.add_collection(patch_col)
 
    fig.tight_layout()
 
    return fig

def compute_interaction_maps(experiment_folder: str, long_bins, lat_bins):
    """
    Computes the interaction maps and saves the results as plots and csv files
    """

    def make_json_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [make_json_serializable(v) for v in obj]
        elif isinstance(obj, np.generic):
            return obj.item()
        else:
            return obj

    def save_list(data, filename):
        file_path = os.path.join(experiment_folder, filename)

        clean_data = make_json_serializable(data)

        with open(file_path, "w") as f:
            json.dump(clean_data, f, indent = 4)
    
    os.makedirs(os.path.join(experiment_folder, "csv"), exist_ok = True)
    os.makedirs(os.path.join(experiment_folder, "plots"), exist_ok = True)
    
    '''
    # ========== STOP SIGNS INTERACTIONS ==========

    # Open stop signs interactions file
    stop_signs_interactions_file_path = os.path.join(experiment_folder, "total_stop_signs_interactions.json")

    if os.path.exists(stop_signs_interactions_file_path):
        with open(stop_signs_interactions_file_path, "r") as f:
            stop_signs_interactions = json.load(f)

        # Compute interactions map and unique interactions
        stop_signs_interactions_map, stop_signs_unique_interactions = compute_map(stop_signs_interactions, long_bins, lat_bins)

        # Save interactions map and unique interactions
        save_list(stop_signs_unique_interactions, "total_stop_signs_unique_interactions.json")
        pd.DataFrame(stop_signs_interactions_map).to_csv(
            os.path.join(experiment_folder, "csv", "total_interaction_map.csv"),
            index = False,
            header = False
        )
        
        # Plot interactions map
        fig = plot_interaction_map(stop_signs_interactions_map, long_bins, lat_bins, "Stop Signs Interactions Map")
        plt.savefig(os.path.join(experiment_folder, "plots", "stop_signs_interactions_map.png"), dpi = 500)
        plt.close(fig)

    # ========== TRAFFIC LIGHTS INTERACTIONS ==========

    # Open traffic lights interactions file
    traffic_lights_interactions_file_path = os.path.join(experiment_folder, "total_traffic_lights_interactions.json")

    if os.path.exists(traffic_lights_interactions_file_path):
        with open(traffic_lights_interactions_file_path, "r") as f:
            traffic_lights_interactions = json.load(f)

        # Compute interactions map and unique interactions
        traffic_lights_interactions_map, traffic_lights_unique_interactions = compute_map(traffic_lights_interactions, long_bins, lat_bins)

        # Save interactions map and unique interactions
        save_list(traffic_lights_unique_interactions, "total_traffic_lights_unique_interactions.json")
        pd.DataFrame(traffic_lights_interactions_map).to_csv(
            os.path.join(experiment_folder, "csv", "total_interaction_map.csv"),
            index = False,
            header = False
        )

        # Plot interactions map
        fig = plot_interaction_map(traffic_lights_interactions_map, long_bins, lat_bins, "Traffic Lights Interactions Map")
        plt.savefig(os.path.join(experiment_folder, "plots", "traffic_lights_interactions_map.png"), dpi = 500)
        plt.close(fig)

    # ========== VEHICLES INTERACTIONS ==========

    # Open vehicles interactions file
    vehicles_interactions_file_path = os.path.join(experiment_folder, "total_vehicles_interactions.json")

    if os.path.exists(traffic_lights_interactions_file_path):
        with open(vehicles_interactions_file_path, "r") as f:
            vehicles_interactions = json.load(f)

        # Compute interactions map and unique interactions
        vehicles_interactions_map, vehicles_unique_interactions = compute_map(vehicles_interactions, long_bins, lat_bins)

        # Save interactions map and unique interactions
        save_list(vehicles_unique_interactions, "total_vehicles_unique_interactions.json")
        pd.DataFrame(vehicles_interactions_map).to_csv(
            os.path.join(experiment_folder, "csv", "total_interaction_map.csv"),
            index = False,
            header = False
        )

        # Plot interactions map
        fig = plot_interaction_map(vehicles_interactions_map, long_bins, lat_bins, "Vehicles Interactions Map")
        plt.savefig(os.path.join(experiment_folder, "plots", "vehicles_interactions_map.png"), dpi = 500)
        plt.close(fig)
    '''

    # ========== TOTAL INTERACTIONS ==========

    # Open total interactions file
    interactions_maps_file_path = os.path.join(experiment_folder, "interaction_maps.json")
    with open(interactions_maps_file_path, "r") as f:
        interaction_maps = json.load(f)

    rows = len(long_bins) + 1
    cols = len(lat_bins) + 1

    # Initialize the interaction map and the unique interactions dictionary
    interaction_map = np.zeros((rows, cols), dtype = int)

    for exp_id, int_map in interaction_maps.items():
        interaction_map += int_map

    # Plot interactions map
    fig = plot_interaction_map(interaction_map, long_bins, lat_bins, "")
    plt.savefig(os.path.join(experiment_folder, "plots", "interaction_map.png"), dpi = 500)
    plt.close(fig)

def interactions_collisions_plots(data_map: dict, output_path: str, aggregate: bool, aggregated_data_load: bool):
    """
    Generates the comparison plot between Evita and DoppelTest for the interactions or collisions metrics and saves the result in the output folder
    """

    all_data = []

    # Iterate over each map and aggregated metric data paths lists
    for map_name in data_map.keys():
        map_data = data_map[map_name]
        for framework, file_path in map_data.items():
            if file_path is None or not os.path.exists(file_path):
                print(f"Warning: File not found for framework '{framework}' in map '{map_name}'. Expected at: {file_path}")
                continue

            if aggregated_data_load and aggregate:
                file_path = file_path.replace("total_", "aggregated_")
                
            data = load_json_data(file_path, aggregate)

            for experiment_id, values in data.items():
                # Aggregated: one value per run. Not aggregated: one value per scenario of the run
                if isinstance(values, list):
                    values = values
                else:
                    values = [values]

                for value in values:
                    all_data.append({"Map": MAP_NAMES_MAPPING.get(map_name, map_name),
                                    "Run": experiment_id,
                                    "Metric": value,
                                    "Framework": framework})

    # Create DataFrame with the collected data
    df = pd.DataFrame(all_data)

    if df.empty:
        print("No data available for the provided data map. Skipping plot generation.")
        return {}

    # Add a virtual map "All" aggregating all maps for each framework
    if len(df["Map"].unique()) > 1:
        all_df = df.copy()
        all_df["Map"] = "All"
        df = pd.concat([df, all_df], ignore_index = True)

    # Initialize the figure and axis for the boxplot
    fig, ax = plt.subplots(figsize = (12, 5))
    sns.set_style("ticks")

    # Define colors for each framework's data
    # Generate a color palette from a colormap based on the frameworks considered
    frameworks = df["Framework"].unique()
    palette = framework_palette(frameworks)
    
    # Plot the boxplot
    sns.boxplot(
        data = df, 
        x = "Map", 
        y = "Metric", 
        hue = "Framework", 
        palette = palette,
        linewidth = 1,
        fliersize = 4,
        width = 0.8,
        gap = 0.2,
        flierprops = {"marker": "o", "markeredgecolor": "gray"},
        ax = ax
    )

    # Styling
    ax.legend(loc = 'best')
    ax.set_xlabel("")
    ax.set_ylabel("")
    sns.despine(top = False, right = False)

    ax.margins(x = 0.05)
    
    plt.tight_layout()
    
    # Save boxplot to file
    fig.savefig(output_path, dpi = 800)
    plt.close(fig)

    # Compute effect size for every pair of frameworks
    effect_sizes = {}

    # Compute effect size for each map
    for map_name in data_map.keys():
        frameworks_data = {}
        effect_sizes[map_name] = {}
        
        for framework in frameworks:
            data = df[(df["Map"] == MAP_NAMES_MAPPING.get(map_name, map_name)) & (df["Framework"] == framework)]["Metric"].to_list()

            if len(data) != 0:
                frameworks_data[framework] = data

        for framework_1, framework_2 in combinations(frameworks_data.keys(), 2):
            data_framework_1 = frameworks_data[framework_1]
            data_framework_2 = frameworks_data[framework_2]

            if len(data_framework_1) != 0 and len(data_framework_2) != 0:
                effect_size = (*compute_effect_size(data_framework_1, data_framework_2), compute_p_value(data_framework_1, data_framework_2))
            else:
                effect_size = (-1, "n/a", None)

            effect_sizes[map_name][f"{framework_1}_{framework_2}"] = effect_size

    return effect_sizes

def load_json_data(file_path: str, aggregate: bool = True) -> dict:
    """
    Loads JSON data from a file and optionally aggregates data by experiment ID.
    """

    with open(file_path, "r") as f:
        data = json.load(f)

    if not aggregate:
        return data

    aggregated_data = {}

    for experiment, values in data.items():
        if isinstance(values, list):
            aggregated_data[experiment] = sum(value for value in values if isinstance(value, int) and not isinstance(value, bool))
        elif isinstance(values, int) and not isinstance(values, bool):
            # Handle values that are already aggregated.
            aggregated_data[experiment] = values
        else:
            raise ValueError(f"Unexpected data type for experiment '{experiment}': {type(values).__name__}")

    return aggregated_data

# The traffic-rule violations (scenario_violations.json, by scripts/apollo_violations.py)
VIOLATION_KINDS = ["stop_sign", "traffic_light", "speeding"]


def violations_plots(data_map: dict, output_folder_path: str, aggregate: bool = False):
    """
    Comparison plots of the traffic-rule violations, one per kind, named and placed as the other metrics:
    <output_folder_path>/<kind>_violations_comparison.png (output_folder_path: aggregated_experiments_plots, one value per
    run, the run's total; or single_scenarios_plots, one value per scenario). Returns {kind: {map: {pair: effect size}}}.
    """
    violations = VIOLATION_KINDS
    violations_effect_size_data = {}

    # Iterate over each violation type
    for i in range(3):
        violations_effect_size_data[violations[i]] = {}
        # This kind's values only
        all_data = []

        # Iterate over each map and aggregated metric data paths lists
        for map_name in data_map.keys():
            map_data = data_map[map_name]
            for framework, file_path in map_data.items():
                if file_path is None or not os.path.exists(file_path):
                    print(f"Warning: File not found for framework '{framework}' in map '{map_name}'. Expected at: {file_path}")
                    continue

                # Per run: {"stop_sign": [...], "traffic_light": [...], "speeding": [...]}, per-scenario counts: loaded as
                # they are (aggregating would reject the per-run dictionaries)
                data = load_json_data(file_path, False)

                for val in data.values():
                    # Per run: the run's total; per scenario: each scenario's count
                    counts = val.get(violations[i], [])
                    values = [sum(counts)] if aggregate else counts
                    for value in values:
                        all_data.append({"Map": MAP_NAMES_MAPPING.get(map_name, map_name), "Violations": value, "Framework": framework})
            
        # Create DataFrame with the collected data for the current violation type
        df = pd.DataFrame(all_data)

        if df.empty:
            print(f"No {violations[i]} violations data available. Skipping its plot.")
            continue

        # Add a virtual map "All" aggregating all maps for each framework
        if len(df["Map"].unique()) > 1:
            all_df = df.copy()
            all_df["Map"] = "All"
            df = pd.concat([df, all_df], ignore_index = True)

        # Initialize the figure and axis for the boxplot
        fig, ax = plt.subplots(figsize = (7, 4))
        sns.set_style("ticks")
        
        # Define colors for each framework's data
        # Generate a color palette from a colormap based on the frameworks considered
        frameworks = df["Framework"].unique()
        palette = framework_palette(frameworks)
        
        # Plot data
        sns.boxplot(
            data = df, 
            x = "Map", 
            y = "Violations", 
            hue = "Framework", 
            palette = palette,
            linewidth = 1,
            fliersize = 4,
            width = 0.8,
            gap = 0.2,
            flierprops = {"marker": "o", "markeredgecolor": "gray"},
            ax = ax
        )

        # Styling
        ax.legend(loc = 'best')
        ax.set_xlabel("")
        ax.set_ylabel("")
        sns.despine(top = False, right = False)
        
        ax.margins(x = 0.05)
        
        plt.tight_layout()

        # Save boxplot to file
        fig.savefig(os.path.join(output_folder_path, f"{violations[i]}_violations_comparison.png"), dpi = 800)
        plt.close(fig)


         # Compute effect size for each map
        for map_name in data_map.keys():
            frameworks_data = {}
            violations_effect_size_data[violations[i]][map_name] = {}
            for framework in frameworks:
                data = df[(df["Map"] == MAP_NAMES_MAPPING.get(map_name, map_name)) & (df["Framework"] == framework)]["Violations"].to_list()
    
                if len(data) != 0:
                    frameworks_data[framework] = data
    
            for framework_1, framework_2 in combinations(frameworks_data.keys(), 2):
                data_framework_1 = frameworks_data[framework_1]
                data_framework_2 = frameworks_data[framework_2]
    
                if len(data_framework_1) != 0 and len(data_framework_2) != 0:
                    effect_size = (*compute_effect_size(data_framework_1, data_framework_2), compute_p_value(data_framework_1, data_framework_2))
                else:
                    effect_size = (-1, "n/a", None)
    
                violations_effect_size_data[violations[i]][map_name][f"{framework_1}_{framework_2}"] = effect_size

    return violations_effect_size_data

def generate_statistics_plots(data_map: dict, framework_labels: list, output_folder_path: str):
    """
    Generates the comparison plots between Evita and DoppelTest for the generation statistics metrics
    """
    effect_sizes = {}

    # Iterate over each generation statistic and corresponding data paths list
    for statistic, statistic_data in data_map.items():
        all_data = []
        
        for map_name in statistic_data.keys():
            map_data = statistic_data[map_name]
            for framework, file_path in map_data.items():
                data = load_json_data(file_path)

                for experiment_id, val in data.items():
                    all_data.append({"Map": MAP_NAMES_MAPPING.get(map_name, map_name),
                                     "Run": experiment_id,
                                     f"{statistic}": val,
                                     "Framework": framework}
                                     )
        
        # Create DataFrame with the collected data for the current generation statistic
        df = pd.DataFrame(all_data)

        # Initialize the figure and axis for the boxplot
        fig, ax = plt.subplots(figsize = (12, 5))
        sns.set_style("ticks")
        
        # Define colors for each framework's data
        # Generate a color palette from a colormap based on the frameworks considered
        frameworks = df["Framework"].unique()
        palette = framework_palette(frameworks)
        
        # Plot data
        sns.boxplot(
            data = df, 
            x = "Map", 
            y = f"{statistic}", 
            hue = "Framework", 
            palette = palette,
            linewidth = 1,
            fliersize = 4,
            width = 0.8,
            gap = 0.2,
            flierprops = {"marker": "o", "markeredgecolor": "gray"},
            ax = ax
        )

        # Styling
        ax.legend(loc = 'best')
        ax.set_xlabel("")
        ax.set_ylabel("")
        sns.despine(top = False, right = False) 

        ax.margins(x = 0.05)
        
        plt.tight_layout()
        
        # Save boxplot to file
        output_file_path = os.path.join(output_folder_path, "aggregated_experiments_plots", f"{statistic}_comparison.png")
        fig.savefig(output_file_path, dpi = 800)
        
        plt.close(fig)

        for label in framework_labels:
            # Initialize the figure and axis for the boxplot
            fig, ax = plt.subplots(figsize = (7, 4))
            sns.set_style("ticks")

            # Add a virtual map "All" aggregating all maps for each framework
            if len(df["Map"].unique()) > 1:
                all_df = df.copy()
                all_df["Map"] = "All"
                df = pd.concat([df, all_df], ignore_index = True)

            # Plot single framework data
            sns.boxplot(
                data = df[(df["Framework"] == label)],
                x = "Map", 
                y = f"{statistic}", 
                hue = "Framework", 
                palette = palette,
                linewidth = 1,
                fliersize = 4,
                width = 0.8,
                gap = 0.2,
                flierprops = {"marker": "o", "markeredgecolor": "gray"},
                ax = ax
            )

            # Styling
            ax.legend(loc = 'best')
            ax.set_xlabel("")
            ax.set_ylabel("")
            sns.despine(top = False, right = False) 

            ax.margins(x = 0.05)
            
            plt.tight_layout()
            
            # Save boxplot to file
            output_file_path = os.path.join(output_folder_path, "frameworks_statistical_plots", f"{label}_{statistic}_comparison.png")
            fig.savefig(output_file_path, dpi = 800)
            
            plt.close(fig)

            # Compute effect size for every pair of frameworks
            # Compute effect size for each map

            effect_sizes[statistic] = {}

            for map_name in statistic_data.keys():
                frameworks_data = {}
                effect_sizes[statistic][map_name] = {}
                for framework in frameworks:
                    data = df[(df["Map"] == MAP_NAMES_MAPPING.get(map_name, map_name)) & (df["Framework"] == framework)][f"{statistic}"].to_list()

                    if len(data) != 0:
                        frameworks_data[framework] = data

                for framework_1, framework_2 in combinations(frameworks_data.keys(), 2):
                    data_framework_1 = frameworks_data[framework_1]
                    data_framework_2 = frameworks_data[framework_2]

                    if len(data_framework_1) != 0 and len(data_framework_2) != 0:
                        effect_size = (*compute_effect_size(data_framework_1, data_framework_2), compute_p_value(data_framework_1, data_framework_2))
                    else:
                        effect_size = (-1, "n/a", None)

                    effect_sizes[statistic][map_name][f"{framework_1}_{framework_2}"] = effect_size

    return effect_sizes

def generate_percentage_valid_scenarios_plot(valid_data_map: dict, generated_data_map: dict, output_folder_path: str):
    """
    Generates the comparison plot between Evita and DoppelTest for the percentage of valid scenarios generated
    """

    all_valid_data = []
    all_generated_data = []
    
    for map_name in valid_data_map.keys():
        valid_map_data = valid_data_map[map_name]
        generated_map_data = generated_data_map[map_name]

        for framework in valid_map_data.keys():
            valid_file_path = valid_map_data[framework]
            generated_file_path = generated_map_data[framework]

            valid_data = load_json_data(valid_file_path)

            for _, val in valid_data.items():
                all_valid_data.append({"Map": MAP_NAMES_MAPPING.get(map_name, map_name), "Valid": val, "Framework": framework})

            generated_data = load_json_data(generated_file_path)
            for _, val in generated_data.items():
                all_generated_data.append({"Map": MAP_NAMES_MAPPING.get(map_name, map_name), "Generated": val, "Framework": framework})

    # Create DataFrame with the collected data
    valid_df = pd.DataFrame(all_valid_data)
    generated_df = pd.DataFrame(all_generated_data)

    # Add a virtual map "All" aggregating all maps for each framework
    if len(valid_df["Map"].unique()) > 1:
        all_df = valid_df.copy()
        all_df["Map"] = "All"
        valid_df = pd.concat([valid_df, all_df], ignore_index = True)

        all_df = generated_df.copy()
        all_df["Map"] = "All"
        generated_df = pd.concat([generated_df, all_df], ignore_index = True)

    # Percentages of all frameworks, for the combined plot
    all_percentage_data = []

    for framework in valid_df["Framework"].unique():
        percentage_data = []
        
        for map_name in valid_df["Map"].unique():
            valid_count = valid_df[(valid_df["Framework"] == framework) & (valid_df["Map"] == map_name)]["Valid"].sum()
            generated_count = generated_df[(generated_df["Framework"] == framework) & (generated_df["Map"] == map_name)]["Generated"].sum()

            if generated_count > 0:
                percentage_valid = (valid_count / generated_count) * 100
            else:
                percentage_valid = 0

            percentage_data.append({
                "Map": map_name,
                "Framework": framework,
                "Percentage": percentage_valid
                })

        all_percentage_data.extend(percentage_data)                
        percentage_df = pd.DataFrame(percentage_data)

        if percentage_df.empty:
            print(f"No data available for framework: {framework}. Skipping plot generation.")
            continue

        fig, ax = plt.subplots(figsize = (12, 5))

        sns.set_style("ticks")

        sns.barplot(
            data = percentage_df,
            x = "Map",
            y = "Percentage",
            dodge = True,
            errorbar = None,
            ax = ax
        )

        ax.set_title(f"{framework}: % Valid Scenarios", fontsize = 14, pad = 15)
        ax.set_xlabel("Map")
        ax.set_ylabel("% Scenarios")
        ax.set_ylim(0, 100)

        for container in ax.containers:
            labels = [
                f"{bar.get_height():.1f}%".rstrip("0").rstrip(".")
                if bar.get_height() > 0
                else ""
                for bar in container
            ]

            ax.bar_label(
                container,
                labels = labels,
                padding = 3,
                fontsize = 9
            )

        sns.despine()

        plt.tight_layout()

        fig.savefig(os.path.join(output_folder_path, "frameworks_statistical_plots", f"{framework}_valid_scenarios_comparison.png"), dpi = 500, bbox_inches = "tight")

        plt.close(fig)

        # Combined plot: percentage of valid scenarios of every framework, per map
        all_percentage_df = pd.DataFrame(all_percentage_data)
    
        if all_percentage_df.empty:
            print("No valid scenarios data available. Skipping the combined plot.")
            return
    
        frameworks = list(all_percentage_df["Framework"].unique())
    
        fig, ax = plt.subplots(figsize = (12, 5))
        sns.set_style("ticks")
    
        sns.barplot(
            data = all_percentage_df,
            x = "Map",
            y = "Percentage",
            hue = "Framework",
            hue_order = frameworks,
            palette = framework_palette(frameworks),
            dodge = True,
            errorbar = None,
            ax = ax
        )
    
        ax.set_title("% Valid Scenarios", fontsize = 14, pad = 15)
        ax.set_xlabel("Map")
        ax.set_ylabel("% Scenarios")
        ax.set_ylim(0, 110)            # room for the labels above 100 % bars
    
        for container in ax.containers:
            labels = [f"{bar.get_height():.0f}%" if bar.get_height() > 0 else "" for bar in container]
            ax.bar_label(container, labels = labels, padding = 2, fontsize = 7)
    
        ax.legend(title = "Framework", loc = "upper center", bbox_to_anchor = (0.5, -0.15), ncol = len(frameworks), frameon = False)
        sns.despine()
    
        plt.tight_layout()
    
        fig.savefig(os.path.join(output_folder_path, "aggregated_experiments_plots", "valid_scenarios_percentage_comparison.png"), dpi = 500, bbox_inches = "tight")
    
        plt.close(fig)
        
def agents_number_plots(vehicles_data_map: dict, valid_data_map: dict, output_folder_path: str):
    """
    Generates the comparison plots between Evita and DoppelTest for the number of agents in the scenarios
    """

    all_valid_data = []
            
    for map_name, map_data in valid_data_map.items():
        for framework, file_path in map_data.items():
            data = load_json_data(file_path)

            for _, val in data.items():
                all_valid_data.append({"Map": MAP_NAMES_MAPPING.get(map_name, map_name), "Valid": val, "Framework": framework})

    # Create DataFrame with the collected data
    valid_df = pd.DataFrame(all_valid_data)

    frameworks = valid_df["Framework"].unique()

    summed_valid = {}
    for map_name in valid_data_map.keys():
        summed_valid[map_name] = {}
        for framework in frameworks:
            summed_valid[map_name][framework] = valid_df[(valid_df["Framework"] == framework) & (valid_df["Map"] == MAP_NAMES_MAPPING.get(map_name, map_name))]["Valid"].sum()

    statistics = {}
    
    # Iterate over each map and aggregated metric data paths lists
    for map_name, map_data in vehicles_data_map.items():
        all_data = {}
        statistics[map_name] = {}

        for framework, file_path in map_data.items():
            vehicle_count_list = []

            with open(file_path, "r") as f:
                data = json.load(f)

            for _, val in data.items():
                vehicle_count_list.extend(val)

            if len(vehicle_count_list) == 0:
                print(f"No vehicle data available for framework: {framework} in map: {map_name}. Skipping statistics computation.")
                continue

            statistics[map_name][framework] = {
                "Mean": round(mean(vehicle_count_list), 2),
                "Median": median(vehicle_count_list)
            }

            all_data[framework] = dict(Counter(vehicle_count_list))

        percentage_data = []

        for framework in frameworks:
            # Skip frameworks that don't have vehicle data
            if framework not in all_data:
                continue

            scenarios_count = all_data[framework]

            # Percentages of the scenarios with vehicle data (executed and evaluated).
            # The valid count from performance.csv also includes scenarios skipped when the budget was over, which have no data
            total_scenarios = sum(scenarios_count.values())

            for n in sorted(scenarios_count.keys()):
                # Ignore scenarios with fewer than 2 agents and more than 8 agents for
                if n < 2 or n > 8:
                    continue
                
                percentage = (scenarios_count[n] / total_scenarios) * 100

                percentage_data.append({
                    "Agents": n,
                    "Framework": framework,
                    "Percentage": percentage
                })

        percentage_df = pd.DataFrame(percentage_data)

        if percentage_df.empty:
            print(f"No data available for map: {map_name}. Skipping plot generation.")
            continue

        fig, ax = plt.subplots(figsize=(12, 5))

        sns.set_style("ticks")

        sns.barplot(
            data = percentage_df,
            x = "Agents",
            y = "Percentage",
            hue = "Framework",
            hue_order = [framework for framework in frameworks if framework in all_data],
            palette = framework_palette(frameworks),
            dodge = True,
            errorbar = None,
            width = 0.9,
            ax = ax
        )

        ax.set_title(MAP_NAMES_MAPPING.get(map_name, map_name), fontsize = 14, pad = 15)
        ax.set_xlabel("# Agents")
        ax.set_ylabel("% Scenarios")

        # Make sure all agent counts are shown
        agent_counts = sorted(percentage_df["Agents"].unique())
        ax.set_xticks(range(len(agent_counts)))
        ax.set_xticklabels(agent_counts)

        for container in ax.containers:
            labels = [
                f"{bar.get_height():.1f}%".rstrip("0").rstrip(".")
                if bar.get_height() > 0
                else ""
                for bar in container
            ]

            ax.bar_label(
                container,
                labels = labels,
                padding = 3,
                fontsize = 7
            )

        sns.despine()

        ax.legend(title = "Framework", loc = "best")

        plt.tight_layout()

        fig.savefig(os.path.join(output_folder_path, "agents_percentage_distribution", f"{MAP_NAMES_MAPPING.get(map_name, map_name)}_scenario_vehicles_comparison.png"), dpi = 500, bbox_inches = "tight")

        plt.close(fig)

    vehicle_number_statistics_file_path = os.path.join(output_folder_path, "vehicle_number_statistics.json")
    with open(vehicle_number_statistics_file_path, "w") as f:
        json.dump(statistics, f, indent = 4)

def initialize_effect_size(experiments_folder_paths: list, experiments_labels: list, effect_size_columns: dict, additional_columns: dict) -> tuple:
    """
    Initializes the effect size data dictionary with the required structure
    """
    effect_size_results = {}
    effect_size_data = {}
    maps_folders = None

    # Extract map folders from experiment folders
    for experiment_folder_path in experiments_folder_paths:
        maps = set([f for f in os.listdir(experiment_folder_path) if os.path.isdir(os.path.join(experiment_folder_path, f)) and f != "interactions_collisions_analysis"])

        if maps_folders is None:
            maps_folders = maps
        else:
            maps_folders &= maps

    # Initialize effect size results and data dictionaries
    for effect_size_column in effect_size_columns.keys():
        effect_size_results[effect_size_column] = {
            "aggregated_experiments_plots": {},
            "single_scenarios_plots": {},
        }
        effect_size_data[effect_size_column] = {}
        
        for map_folder in maps_folders:
            effect_size_results[effect_size_column]["aggregated_experiments_plots"][map_folder] = None
            effect_size_results[effect_size_column]["single_scenarios_plots"][map_folder] = None
            effect_size_data[effect_size_column][map_folder] = {}
        
            for experiment_label in experiments_labels:
                effect_size_data[effect_size_column][map_folder][experiment_label] = None

    # Initialize additional columns in effect size data dictionary
    for additional_column in additional_columns.keys():
        effect_size_data[additional_column] = {}

        for map_folder in maps_folders:
            effect_size_data[additional_column][map_folder] = {}
            
            for experiment_label in experiments_labels:
                effect_size_data[additional_column][map_folder][experiment_label] = None

    return effect_size_results, effect_size_data, maps_folders

# ========== TASK TIMES ==========
 
# Tasks measured by EVITA's task timer, in pipeline order ("unmeasured" is the time between measured tasks)
# Apollo's simulation tasks (absent from FrenetiX runs, so zero there): its preparation, the runner (its own time and
# its phases, as in evita/timing.py), reading the trace, the health check, and the container restarts (budget paused)
APOLLO_TASKS = (["simulation.apollo_preparation", "simulation.apollo_runner"] +
                [f"simulation.apollo_runner.{phase}" for phase in ["startup", "scenario_loading", "instances", "readiness", "setup",
                                                                   "scenario", "recorders", "run_scenario", "export"]] +
                ["simulation.apollo_trace", "simulation.apollo_health", "simulation.apollo_maintenance"])
TASK_TIMES_TASKS = ["generation", "validation", "debug_plots", "execution_preparation", "simulation"] + APOLLO_TASKS + [
                    "evaluation", "evaluation.planned_trajectories", "evaluation.frenetix_metrics", "evaluation.danger",
                    "evaluation.interactions", "evaluation.collisions", "evaluation.missed_goals", "evaluation.emergencies",
                    "evaluation.database", "fitness", "checkpoints", "report", "unmeasured"]
 
# Aggregated view: each group adds up its tasks (mutation, crossover and sampling are part of "generation")
TASK_TIMES_GROUPS = {
    "Generation": ["generation"],
    "Validation": ["validation"],
    "Simulation": ["execution_preparation", "simulation"] + APOLLO_TASKS,
    "Evaluation": ["evaluation", "evaluation.planned_trajectories", "evaluation.frenetix_metrics", "evaluation.danger",
                   "evaluation.interactions", "evaluation.collisions", "evaluation.missed_goals", "evaluation.emergencies",
                   "evaluation.database", "fitness"],
    "Other": ["debug_plots", "checkpoints", "report", "unmeasured"],
}
 
# Denominator of the percentages: the run's wall-clock time (all tasks, counted in the budget or not, add up to it)
TASK_TIMES_TOTAL = "total (wall clock)"
 
def load_task_times(task_times_data_map: dict) -> pd.DataFrame:
    """
    One row per (map, framework, run, task) with the task's seconds, from the task_times.json files
    ({task: {run: seconds}}). Runs without a value for a task (e.g., no debug plots) get 0 for that task.
    """
    rows = []
 
    for map_name, map_data in task_times_data_map.items():
        for framework, file_path in map_data.items():
            if not file_path or not os.path.exists(file_path):
                continue
 
            with open(file_path, "r") as f:
                task_times = json.load(f)
 
            runs = sorted({run for values in task_times.values() for run in values})
            for run in runs:
                # Wall clock of the run; if missing, the sum of its tasks (the same by construction)
                total = task_times.get(TASK_TIMES_TOTAL, {}).get(run)
                if total is None:
                    total = sum(task_times.get(task, {}).get(run, 0.0) for task in TASK_TIMES_TASKS)
 
                for task in TASK_TIMES_TASKS + [TASK_TIMES_TOTAL]:
                    seconds = total if task == TASK_TIMES_TOTAL else task_times.get(task, {}).get(run, 0.0)
                    rows.append({"Map": MAP_NAMES_MAPPING.get(map_name, map_name), "Framework": framework, "Run": run, "Task": task, "Seconds": float(seconds)})
 
    return pd.DataFrame(rows)
 
def _task_times_table(df: pd.DataFrame, components: dict) -> tuple:
    """
    For each (map, framework): mean minutes per run of each component, and its percentage of the wall-clock time.
    `components` maps each plotted component to the tasks it adds up.
    """
    task_to_component = {task: component for component, tasks in components.items() for task in tasks}
 
    tasks_df = df[df["Task"] != TASK_TIMES_TOTAL].copy()
    tasks_df["Component"] = tasks_df["Task"].map(task_to_component)
    tasks_df = tasks_df.dropna(subset = ["Component"])
 
    # Seconds of each component in each run, then mean over runs (minutes) and sum over runs
    per_run = tasks_df.groupby(["Map", "Framework", "Run", "Component"])["Seconds"].sum().reset_index()
    absolute = per_run.groupby(["Map", "Framework", "Component"])["Seconds"].mean().unstack("Component").fillna(0.0) / 60.0
    component_sums = per_run.groupby(["Map", "Framework", "Component"])["Seconds"].sum().unstack("Component").fillna(0.0)
 
    wall_clock = df[df["Task"] == TASK_TIMES_TOTAL].groupby(["Map", "Framework"])["Seconds"].sum()
    percentage = component_sums.div(wall_clock, axis = 0) * 100.0
 
    order = [component for component in components if component in absolute.columns]
    return absolute[order], percentage[order]
 
def _plot_task_times(table: pd.DataFrame, framework_labels: list, ylabel: str, title: str, output_file: str, colors: dict) -> None:
    """
    One panel per map; in each panel, one stacked bar per framework with the components of `table`.
    """
    maps = list(dict.fromkeys(table.index.get_level_values("Map")))

    # The virtual map "All" comes last, as in the other plots
    maps = [m for m in maps if m != "All"] + [m for m in maps if m == "All"]
    fig, axes = plt.subplots(1, len(maps), figsize = (max(4.0, 2.2 * len(maps) + 2.5), 5), sharey = True, squeeze = False)
 
    for ax, map_name in zip(axes[0], maps):
        map_table = table.xs(map_name, level = "Map")
        frameworks = [framework for framework in framework_labels if framework in map_table.index]
        bottom = np.zeros(len(frameworks))
 
        for component in table.columns:
            values = map_table.reindex(frameworks)[component].to_numpy()
            ax.bar(range(len(frameworks)), values, bottom = bottom, color = colors[component], label = component, width = 0.7, edgecolor = "white", linewidth = 0.3)
            bottom += values
 
        ax.set_title(map_name)
        ax.set_xticks(range(len(frameworks)))
        ax.set_xticklabels(frameworks, rotation = 45, ha = "right")
        ax.grid(axis = "y", alpha = 0.3)
 
    axes[0][0].set_ylabel(ylabel)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc = "center left", bbox_to_anchor = (1.0, 0.5), fontsize = 8, frameon = False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_file, dpi = 500, bbox_inches = "tight")
    plt.close(fig)
 
def generate_task_times_plots(task_times_data_map: dict, framework_labels: list, output_folder_path: str) -> None:
    """
    Plots of the time spent in each task, per map (and all maps together) and framework:
      - per task and grouped (Generation, Validation, Simulation, Evaluation, Other);
      - absolute (mean minutes per run) and percentage (of the runs' wall-clock time).
    Also saves the plotted values in task_times_summary.json.
    """
    df = load_task_times(task_times_data_map)
    if df.empty:
        print("No task_times.json found. Skipping task times plots.")
        return
 
    # Virtual map "All" aggregating all maps
    if df["Map"].nunique() > 1:
        all_df = df.copy()
        # Run names repeat across maps (e.g., run_1 on every map): identify each run by its map too
        all_df["Run"] = all_df["Map"] + "/" + all_df["Run"].astype(str)
        all_df["Map"] = "All"
        df = pd.concat([df, all_df], ignore_index = True)
 
    output_folder = os.path.join(output_folder_path, "time_task_plots")
    os.makedirs(output_folder, exist_ok = True)
 
    task_cmap = plt.get_cmap("tab20")
    configurations = {
        "tasks": ({task: [task] for task in TASK_TIMES_TASKS}, {task: task_cmap(i % 20) for i, task in enumerate(TASK_TIMES_TASKS)}),
        "groups": (TASK_TIMES_GROUPS, dict(zip(TASK_TIMES_GROUPS, ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8C8C8C"]))),
    }
 
    summary = {}
    for configuration, (components, colors) in configurations.items():
        absolute, percentage = _task_times_table(df, components)
 
        _plot_task_times(absolute, framework_labels, "Mean time per run (minutes)", f"Time per {'task' if configuration == 'tasks' else 'task group'}",
                         os.path.join(output_folder, f"task_times_{configuration}_absolute.png"), colors)
        _plot_task_times(percentage, framework_labels, "Share of the run's wall-clock time (%)", f"Time per {'task' if configuration == 'tasks' else 'task group'} (%)",
                         os.path.join(output_folder, f"task_times_{configuration}_percentage.png"), colors)
 
        summary[configuration] = {
            "absolute_minutes": {f"{m} | {f}": row.round(3).to_dict() for (m, f), row in absolute.iterrows()},
            "percentage_of_wall_clock": {f"{m} | {f}": row.round(3).to_dict() for (m, f), row in percentage.iterrows()},
        }
 
    with open(os.path.join(output_folder_path, "time_task_plots", "task_times_summary.json"), "w") as f:
        json.dump(summary, f, indent = 4)

def generate_comparison_plots(experiments_folder_paths: list, experiments_labels: list, output_folder_path: str):
    """
    Generates the comparison plots between Evita and DoppelTest for the Borregas Ave map and saves the results in the output folder
    """
    
    # Initialize effect size dictionary
    effect_size_columns = {
        "interactions": "total_interactions.json",
        "unique_interactions": "total_unique_interactions.json",
        "collisions": "total_collisions.json",
        "unique_collisions": "total_unique_collisions.json",
        "violations": "scenario_violations.json"
    }
    additional_columns = {
        "generated": "total_generated_scenarios.json",
        "valid": "total_valid_scenarios.json",
        "invalid": "total_invalid_scenarios.json",
        "skipped": "total_skipped_scenarios.json",
        "vehicles_number": "vehicles_number.json",
        "task_times": "task_times.json"
    }

    # Same colour for each framework in every plot
    set_framework_colors(experiments_labels)

    effect_size_results, effect_size_data, maps_folders = initialize_effect_size(experiments_folder_paths, experiments_labels, effect_size_columns,  additional_columns)

    # Compute interaction maps bins
    long_bins, lat_bins = get_interaction_map_bins(N_BINS)

    # Compute and plot interaction maps for both experiments and all maps
    msg = "Processing interaction maps..."
    print("=" * len(msg))
    print(msg)
    print("=" * len(msg))

    for experiment_folder_path, experiment_label in tqdm(zip(experiments_folder_paths, experiments_labels), desc = "Processing experiments"):
        tqdm.write(f"Processing experiment folder: {experiment_folder_path}")
        for map_folder in tqdm(maps_folders, desc = "Processing maps", leave = False):
            tqdm.write(f"Processing map folder: {map_folder}")
            experiment_analysis_folder_path = os.path.join(experiment_folder_path, map_folder, "experiments_analysis")
            compute_interaction_maps(experiment_analysis_folder_path, long_bins, lat_bins)

            for effect_size_column in (effect_size_columns | additional_columns):
                if effect_size_column in additional_columns.keys():
                    effect_size_file_path = os.path.join(experiment_folder_path, map_folder, "experiments_analysis", additional_columns[effect_size_column])
                else:
                    effect_size_file_path = os.path.join(experiment_folder_path, map_folder, "experiments_analysis", effect_size_columns[effect_size_column])
    
                if os.path.exists(effect_size_file_path):
                    effect_size_data[effect_size_column][map_folder][experiment_label] = (effect_size_file_path)
                else:
                    print(f"Warning: {effect_size_column} file not found for experiment '{experiment_label}' in map '{map_folder}'. Expected at: {effect_size_file_path}")
                
    print("Generated interactions maps plot")
    
    for effect_size_column in effect_size_columns.keys():
        files_list = effect_size_data[effect_size_column]

        if effect_size_column == "violations":
            # One metric per kind (<kind>_violations), per run and per scenario, as the other metrics
            effect_size_aggregated_list = violations_plots(files_list, os.path.join(output_folder_path, "aggregated_experiments_plots"), True)
            effect_size_single_list = violations_plots(files_list, os.path.join(output_folder_path, "single_scenarios_plots"), False)
            del effect_size_results["violations"]
            for kind in VIOLATION_KINDS:
                effect_size_results[f"{kind}_violations"] = {
                    "aggregated_experiments_plots": effect_size_aggregated_list.get(kind, {}),
                    "single_scenarios_plots": effect_size_single_list.get(kind, {}),
                }
            print("Generated violations comparison plots")
            continue
        else:
            aggregated_data_load = (effect_size_column in ["unique_interactions", "unique_collisions"])

            output_path = os.path.join(output_folder_path, "aggregated_experiments_plots", f"{effect_size_column}_comparison.png")
            effect_size_aggregated_list = interactions_collisions_plots(files_list, output_path, True, aggregated_data_load)

            output_path = os.path.join(output_folder_path, "single_scenarios_plots", f"{effect_size_column}_comparison.png")
            effect_size_single_list = interactions_collisions_plots(files_list, output_path, False, aggregated_data_load)

        print(f"Generated {effect_size_column} comparison plot")

        for map_folder in effect_size_aggregated_list.keys():
            effect_size_results[effect_size_column]["aggregated_experiments_plots"][map_folder] = effect_size_aggregated_list[map_folder]
            effect_size_results[effect_size_column]["single_scenarios_plots"][map_folder] = effect_size_single_list[map_folder]


    # ========== PLOT GENERATION STATISTICS =========
    data = {
        "generated": effect_size_data["generated"],
        "valid": effect_size_data["valid"],
        "invalid": effect_size_data["invalid"],
        "skipped": effect_size_data["skipped"]
    }
    
    effect_size_list = generate_statistics_plots(data, experiments_labels, output_folder_path)
    effect_size_results["generation_statistics"] = effect_size_list
    generate_percentage_valid_scenarios_plot(effect_size_data["valid"], effect_size_data["generated"], output_folder_path)

    print("Generated generation statistics comparison plots")

    # ========== PLOT AGENTS NUMBER =========
    agents_number_plots(effect_size_data["vehicles_number"], effect_size_data["valid"], output_folder_path)

    print("Generated agents number comparison plots")
    
    # ========== PLOT TASK TIMES =========
    generate_task_times_plots(effect_size_data["task_times"], experiments_labels, output_folder_path)
 
    print("Generated task times plots")

    effect_size_data_file_path = os.path.join(output_folder_path, "effect_size_data.json")
    with open(effect_size_data_file_path, "w") as f:
        json.dump(effect_size_results, f, indent = 4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Generate comparison plots for multiple experiments.")

    parser.add_argument(
        "--experiments",
        nargs = "+",
        required = True,
        help = "Paths to the experiment folders."
    )

    parser.add_argument(
        "--labels",
        nargs = "+",
        required = True,
        help = "Labels corresponding to each experiment."
    )

    parser.add_argument(
        "--output",
        required = True,
        help = "Output folder path."
    )

    args = parser.parse_args()

    if len(args.experiments) != len(args.labels):
        parser.error("The number of experiment folder paths must match the number of experiment labels.")

    os.makedirs(os.path.join(args.output, "aggregated_experiments_plots"), exist_ok = True)
    os.makedirs(os.path.join(args.output, "single_scenarios_plots"), exist_ok = True)
    os.makedirs(os.path.join(args.output, "agents_percentage_distribution"), exist_ok = True)
    os.makedirs(os.path.join(args.output, "frameworks_statistical_plots"), exist_ok = True)
    

    generate_comparison_plots(args.experiments, args.labels, args.output)