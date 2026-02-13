import os
import math

import torch
import matplotlib.pyplot as plt
import numpy as np
import copy
import yaml
import itertools
from tqdm import tqdm
import pandas as pd


from torch.utils.data import Dataset, DataLoader
from torchdeq import get_deq

from models import AOCCell, FeedbackAOCModel
import torch.optim as optim
from typing import Dict, Optional, Callable
import time


def create_results_grid(result_paths, output_path="sweep_results_grid.png"):
    """
    Create a grid of scatter plots from multiple result CSV files.

    Args:
        result_paths: List of paths to CSV files containing outputs
        output_path: Path to save the grid plot
    """
    import re

    # Parse configuration from paths and load data
    results_data = []

    for path in result_paths:
        try:
            # Extract num_train and spread from path
            # Expected format: .../num_train_{num_train}_spread_{spread}_seed_{seed}_noise_{noise}/outputs.csv
            match = re.search(
                r"num_train_(\d+)_spread_([\d.]+)_seed_(\d+)_noise_([\d.]+)", path
            )
            if not match:
                print(f"Warning: Could not parse configuration from path: {path}")
                continue

            num_train = int(match.group(1))
            spread = float(match.group(2))
            seed = int(match.group(3))
            noise = float(match.group(4))

            # Load the CSV data
            if os.path.exists(path):
                df = pd.read_csv(path)

                # Calculate RMSE
                rmse = np.sqrt(np.mean((df["student_output"] - df["target"]) ** 2))

                results_data.append(
                    {
                        "num_train": num_train,
                        "spread": spread,
                        "seed": seed,
                        "noise": noise,
                        "rmse": rmse,
                        "data": df,
                        "path": path,
                    }
                )
                print(
                    f"Loaded: num_train={num_train}, spread={spread}, RMSE={rmse:.6f}"
                )
            else:
                print(f"Warning: File not found: {path}")

        except Exception as e:
            print(f"Error loading {path}: {e}")
            continue

    if not results_data:
        print("No valid results found!")
        return

    # Get unique values for grid dimensions
    num_train_values = sorted(list(set([r["num_train"] for r in results_data])))
    spread_values = sorted(list(set([r["spread"] for r in results_data])))

    n_rows = len(spread_values)
    n_cols = len(num_train_values)

    print(f"Creating {n_rows}x{n_cols} grid:")
    print(f"num_train values: {num_train_values}")
    print(f"spread values: {spread_values}")

    # Create the grid plot
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))

    # Handle single row/column cases
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)

    # Create lookup dictionary for easy access
    results_lookup = {}
    for result in results_data:
        key = (result["num_train"], result["spread"])
        results_lookup[key] = result

    # Fill the grid
    for i, spread in enumerate(spread_values):
        for j, num_train in enumerate(num_train_values):
            ax = axes[i, j]

            key = (num_train, spread)
            if key in results_lookup:
                result = results_lookup[key]
                df = result["data"]
                rmse = result["rmse"]

                # Create scatter plot
                ax.scatter(
                    df["target"],
                    df["student_output"],
                    alpha=0.6,
                    s=2,
                    color="blue",
                    rasterized=True,
                )

                # Add perfect prediction line
                min_val = min(df["target"].min(), df["student_output"].min())
                max_val = max(df["target"].max(), df["student_output"].max())
                ax.plot(
                    [min_val, max_val],
                    [min_val, max_val],
                    "r--",
                    alpha=0.8,
                    linewidth=1,
                )

                # Set title with configuration and RMSE
                ax.set_title(
                    f"Train: {num_train}\nSpread: {spread:.1f}\nRMSE: {rmse:.4f}",
                    fontsize=10,
                )

                # Set axis properties
                ax.set_xlabel("Target Output", fontsize=9)
                ax.set_ylabel("Student Output", fontsize=9)
                ax.grid(True, alpha=0.3)
                ax.set_aspect("equal", adjustable="box")

                # Set axis limits to be equal
                all_min = min(min_val, min_val)
                all_max = max(max_val, max_val)
                margin = (all_max - all_min) * 0.05
                ax.set_xlim(all_min - margin, all_max + margin)
                ax.set_ylim(all_min - margin, all_max + margin)

            else:
                # No data for this configuration
                ax.text(
                    0.5,
                    0.5,
                    "No Data",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=12,
                    color="red",
                )
                ax.set_title(
                    f"Train: {num_train}\nSpread: {spread:.1f}\nNo Data", fontsize=10
                )
                ax.set_xlabel("Target Output", fontsize=9)
                ax.set_ylabel("Student Output", fontsize=9)
                ax.grid(True, alpha=0.3)

    # # Add main title
    # plt.suptitle(
    #     "Parameter Sweep Results: Student vs Target Outputs", fontsize=16, y=0.98
    # )

    # Adjust layout
    plt.tight_layout()
    plt.subplots_adjust(top=0.94)

    # Save plot
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Grid plot saved to: {output_path}")
    plt.show()

    # Create RMSE summary table
    print(f"\n{'='*60}")
    print("RMSE Summary Table:")
    print(f"{'='*60}")
    print(f"{'num_train':<10} {'spread':<8} {'RMSE':<10} {'File':<30}")
    print(f"{'-'*60}")

    # Sort by RMSE for easy comparison
    sorted_results = sorted(results_data, key=lambda x: x["rmse"])
    for result in sorted_results:
        filename = os.path.basename(os.path.dirname(result["path"]))
        print(
            f"{result['num_train']:<10} {result['spread']:<8.1f} {result['rmse']:<10.6f} {filename:<30}"
        )

    print(f"{'-'*60}")
    print(
        f"Best RMSE: {sorted_results[0]['rmse']:.6f} (num_train={sorted_results[0]['num_train']}, spread={sorted_results[0]['spread']:.1f})"
    )
    print(
        f"Worst RMSE: {sorted_results[-1]['rmse']:.6f} (num_train={sorted_results[-1]['num_train']}, spread={sorted_results[-1]['spread']:.1f})"
    )

    return results_data


def create_rmse_heatmap(results_data, output_path="rmse_heatmap.png"):
    """
    Create a heatmap showing RMSE values across num_train and spread.

    Args:
        results_data: List of result dictionaries from create_results_grid
        output_path: Path to save the heatmap
    """
    # Get unique values for heatmap dimensions
    num_train_values = sorted(list(set([r["num_train"] for r in results_data])))
    spread_values = sorted(list(set([r["spread"] for r in results_data])))

    # Create RMSE matrix
    rmse_matrix = np.full((len(spread_values), len(num_train_values)), np.nan)

    # Create lookup for easy access
    results_lookup = {}
    for result in results_data:
        key = (result["num_train"], result["spread"])
        results_lookup[key] = result["rmse"]

    # Fill the matrix
    for i, spread in enumerate(spread_values):
        for j, num_train in enumerate(num_train_values):
            key = (num_train, spread)
            if key in results_lookup:
                rmse_matrix[i, j] = results_lookup[key]

    # Create heatmap
    plt.figure(
        figsize=(max(8, len(num_train_values) * 1.2), max(6, len(spread_values) * 1.2))
    )

    im = plt.imshow(
        rmse_matrix, cmap="viridis_r", aspect="auto", interpolation="nearest"
    )
    plt.colorbar(im, label="RMSE")

    # Set ticks and labels
    plt.xticks(range(len(num_train_values)), [f"{nt}" for nt in num_train_values])
    plt.yticks(range(len(spread_values)), [f"{s:.1f}" for s in spread_values])
    plt.xlabel("Number of Training Samples")
    plt.ylabel("Spread")
    plt.title("RMSE Heatmap: Parameter Sweep Results")

    # Add text annotations
    for i in range(len(spread_values)):
        for j in range(len(num_train_values)):
            if not np.isnan(rmse_matrix[i, j]):
                color = (
                    "white" if rmse_matrix[i, j] < np.nanmean(rmse_matrix) else "black"
                )
                plt.text(
                    j,
                    i,
                    f"{rmse_matrix[i, j]:.4f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontweight="bold",
                )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"RMSE heatmap saved to: {output_path}")
    plt.show()


def visualize_parameters(model, result_file):
    # Add parameter visualization
    print("\n=== Model Parameter Visualization ===")

    # Get all correction parameters from the trained model
    param_dict = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "corr_" in name:
                param_dict[name] = param.cpu().numpy()

    # Create a comprehensive parameter visualization
    param_names = list(param_dict.keys())
    n_params = len(param_names)

    # Create figure with subplots for each parameter type
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    colors = [
        "steelblue",
        "darkred",
        "forestgreen",
        "orange",
        "purple",
        "brown",
        "pink",
    ]

    for i, param_name in enumerate(param_names):
        if i >= len(axes):
            break

        ax = axes[i]
        param_values = param_dict[param_name].flatten()
        param_short_name = param_name.split(".")[-1]  # Get just the parameter name

        if len(param_values) == 1:
            # Single scalar parameter - show as bar
            ax.bar(
                [0],
                param_values,
                color=colors[i % len(colors)],
                alpha=0.7,
                width=0.5,
            )
            ax.set_xlim(-0.5, 0.5)
            ax.set_xticks([0])
            ax.set_xticklabels(["Value"])
            ax.set_title(f"{param_short_name}\nValue: {param_values[0]:.4f}")
        else:
            # Multiple parameters - show histogram and statistics
            ax.hist(
                param_values,
                bins=min(20, len(param_values) // 2),
                color=colors[i % len(colors)],
                alpha=0.7,
                edgecolor="black",
                linewidth=0.5,
            )

            # Add statistics as text
            mean_val = np.mean(param_values)
            std_val = np.std(param_values)
            min_val = np.min(param_values)
            max_val = np.max(param_values)

            stats_text = f"Mean: {mean_val:.4f}\nStd: {std_val:.4f}\nRange: [{min_val:.3f}, {max_val:.3f}]"
            ax.text(
                0.02,
                0.98,
                stats_text,
                transform=ax.transAxes,
                verticalalignment="top",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
            )

            ax.set_title(f"{param_short_name} Distribution")

        ax.set_ylabel("Frequency" if len(param_values) > 1 else "Value")
        ax.set_xlabel("Parameter Value")
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for i in range(len(param_names), len(axes)):
        axes[i].set_visible(False)

    plt.suptitle(f"Learned Model Parameters", fontsize=16, y=0.95)
    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    plt.savefig(
        result_file,
        dpi=200,
        bbox_inches="tight",
    )
    plt.show()

    # Create a summary table of parameters
    print("\n=== Parameter Summary Table ===")
    print(
        f"{'Parameter':<20} {'Shape':<10} {'Mean':<12} {'Std':<12} {'Min':<12} {'Max':<12}"
    )
    print("-" * 80)

    for param_name in param_names:
        param_values = param_dict[param_name]
        param_short_name = param_name.split(".")[-1]

        if param_values.size == 1:
            print(
                f"{param_short_name:<20} {'scalar':<10} {param_values.item():<12.6f} {'N/A':<12} {'N/A':<12} {'N/A':<12}"
            )
        else:
            mean_val = np.mean(param_values)
            std_val = np.std(param_values)
            min_val = np.min(param_values)
            max_val = np.max(param_values)
            shape_str = f"{param_values.shape}"

            print(
                f"{param_short_name:<20} {shape_str:<10} {mean_val:<12.6f} {std_val:<12.6f} {min_val:<12.6f} {max_val:<12.6f}"
            )

    print("-" * 80)
