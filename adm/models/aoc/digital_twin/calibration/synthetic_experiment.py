import os
import math

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
import matplotlib.pyplot as plt
import numpy as np
import copy
import yaml
import itertools
from tqdm import tqdm
import pandas as pd


from torchdeq import get_deq

from models import AOCCell, FeedbackAOCModel
import torch.optim as optim
from typing import Dict, Optional, Callable
import time

from models.unit_cells.aoc_cell.calibration.trainer import ClosedLoopAOCTrainer
from models.unit_cells.aoc_cell.calibration.data import (
    DataGenerator,
    create_dataloader,
    create_oracle_model,
    add_oracle_targets,
    load_and_split_experimental_data,
)
from models.unit_cells.aoc_cell.calibration.plot import create_results_grid
from models.unit_cells.aoc_cell.calibration.tests import test_parallel_loop
from models.unit_cells.aoc_cell.calibration.eval import eval_test_loader
from omegaconf import DictConfig, OmegaConf
import copy
from models.unit_cells.aoc_cell.calibration.eval import eval_model_vs_target
from models.unit_cells.aoc_cell.calibration.plot import visualize_parameters



epoch_50000 = 2
spreads = [0.2]
readout_noise_stds = [0.02]

def run_synthetic_experiment():
    if generate_oracles:
        for spread in spreads:
            # Create oracle model with ground truth parameters
            oracle_model = create_oracle_model(
                model_class=ClosedLoopAOC,
                cell_args=cell_args,
                spread=spread,
                random_seed=seed + 1,
                corr_alpha_scalar=corr_alpha_scalar,
            )
            torch.save(
                oracle_model.state_dict(),
                f"closed-loop-fit/oracles/oracle_model_spread={spread}_{seed}_alpha_corr_scalar_{corr_alpha_scalar}.pt",
            )

    if train:
        for readout_noise_std in readout_noise_stds:
            for spread in spreads:
                for num_train in num_trains:
                    # Always do same num of train steps as 30 epochs for 50k samples
                    epochs = int(epoch_50000 * 50000 / num_train)
                    # Load the oracle model
                    oracle_model = ClosedLoopAOC(
                        cell_args, corr_alpha_scalar=corr_alpha_scalar
                    )
                    oracle_model.load_state_dict(
                        torch.load(
                            f"closed-loop-fit/oracles/oracle_model_spread={spread}_{seed}_alpha_corr_scalar_{corr_alpha_scalar}.pt"
                        )
                    )
                    oracle_model = oracle_model.to("cuda")

                    # Load the data and add oracle targets
                    data = np.load(
                        f"closed-loop-fit/data/seed_{seed}_{num_train}_setting{setting}_n_alphas_{num_alphas}.npz",
                        allow_pickle=True,
                    )["arr_0"].item()
                    print("Adding oracle targets to dataset...")
                    data_with_targets = add_oracle_targets(
                        data,
                        oracle_model,
                        noise_std=readout_noise_std,
                        device="cuda",
                    )

                    model = ClosedLoopAOC(
                        cell_args, corr_alpha_scalar=corr_alpha_scalar
                    )
                    model = model.to("cuda")

                    test_parallel_loop(model, data_with_targets)

                    # Create dataloaders for train, val, test (now including targets)
                    train_loader = create_dataloader(
                        data_with_targets["train"],
                        batch_size=256,
                        shuffle=True,
                        device="cuda",
                    )

                    val_loader = create_dataloader(
                        data_with_targets["val"],
                        batch_size=512,
                        shuffle=False,
                        device="cuda",
                    )

                    test_loader = create_dataloader(
                        data_with_targets["test"],
                        batch_size=512,
                        shuffle=False,
                        device="cuda",
                    )

                    print(
                        f"Training with {num_train} samples, spread {spread}, noise {readout_noise_std}"
                    )
                    run_id = f"setting{setting}_num_train_{num_train}_spread_{spread}_seed_{seed}_noise_{readout_noise_std}"
                    save_dir = f"closed-loop-fit/checkpoints/{run_id}"
                    trainer = ClosedLoopAOCTrainer(
                        model=model,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        optimizer=optim.Adam(model.parameters(), lr=lr),
                        scheduler=optim.lr_scheduler.StepLR(
                            optimizer=optim.Adam(model.parameters(), lr=lr),
                            step_size=10,
                            gamma=0.1,
                        ),
                        device="cuda",
                        log_interval=50,
                        save_dir=save_dir,
                    )

                    # Train the model to match oracle targets
                    if epochs > 0:
                        trainer.train(
                            num_epochs=epochs, save_best=True, save_every=5
                        )

                    # Optional: Load best model and evaluate
                    trainer.load_checkpoint(f"{save_dir}/best_model.pt")

                    # Test the trained model against oracle over entire test set
                    print(
                        "\n=== Testing trained model vs oracle over entire test set ==="
                    )
                    run_id = f"setting{setting}_num_train_{num_train}_spread_{spread}_seed_{seed}_noise_{readout_noise_std}"
                    result_dir = f"closed-loop-fit/results/{run_id}"
                    os.makedirs(result_dir, exist_ok=True)
                    model.eval()
                    oracle_model.eval()

                    # Evaluate the test loader
                    all_student_outputs, all_targets, total_samples, total_mse = (
                        eval_test_loader(test_loader, model, save_dir=result_dir)
                    )

                    # Compute various metrics
                    student_vs_targets_mse = torch.nn.functional.mse_loss(
                        all_student_outputs, all_targets
                    ).item()
                    rmse = math.sqrt(student_vs_targets_mse)

                    print(f"Test set size: {total_samples} samples")
                    print(f"Student vs Targets MSE: {student_vs_targets_mse:.6f}")
                    print(f"Student vs Targets RMSE: {rmse:.6f}")

                    # Compute element-wise statistics
                    student_target_diff = all_student_outputs - all_targets
                    print(f"\nElement-wise statistics (Student - Target):")
                    print(
                        f"  Mean absolute error: {student_target_diff.abs().mean().item():.6f}"
                    )
                    print(
                        f"  Max absolute error: {student_target_diff.abs().max().item():.6f}"
                    )
                    print(
                        f"  Standard deviation: {student_target_diff.std().item():.6f}"
                    )

                    # Create a histogram of errors
                    plt.figure(figsize=(8, 6))

                    # Scatter plot of predictions vs targets (sample subset for visibility)
                    sample_size = min(1000, len(all_student_outputs))
                    indices = torch.randperm(len(all_student_outputs))[:sample_size]

                    student_sample = all_student_outputs[indices].flatten()
                    target_sample = all_targets[indices].flatten()

                    # Calculate RMSE
                    rmse = torch.sqrt(
                        torch.nn.functional.mse_loss(
                            all_student_outputs, all_targets
                        )
                    ).item()

                    plt.scatter(target_sample, student_sample, alpha=0.5, s=1)
                    plt.plot(
                        [target_sample.min(), target_sample.max()],
                        [target_sample.min(), target_sample.max()],
                        "r--",
                        alpha=0.8,
                    )
                    plt.title(f"DT vs GT outputs (RMSE: {rmse:.6f})")
                    plt.xlabel("Ground truth output")
                    plt.ylabel("Trained DT output")
                    plt.axis("equal")
                    plt.grid(True, alpha=0.3)

                    plt.tight_layout()
                    plt.savefig(f"{result_dir}/dt_vs_gt.png", dpi=200)
                    plt.show()

                    # Add parameter comparison visualization
                    print("\n=== Parameter Comparison Visualization ===")

                    # Get parameters from both models
                    oracle_params = {}
                    student_params = {}

                    with torch.no_grad():
                        for name, param in oracle_model.named_parameters():
                            if "corr_" in name:
                                oracle_params[name] = param.cpu().flatten().numpy()

                        for name, param in model.named_parameters():
                            if "corr_" in name:
                                student_params[name] = param.cpu().flatten().numpy()

                    # Create parameter comparison plots
                    param_names = list(oracle_params.keys())
                    n_params = len(param_names)

                    # Create a figure with space for parameters + 1 additional plot for outputs vs targets
                    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
                    axes = axes.flatten()
                    plt.title(f"n={num_train}")

                    for i, param_name in enumerate(param_names):
                        oracle_vals = oracle_params[param_name]
                        student_vals = student_params[param_name]

                        ax = axes[i]
                        # Handle single point case
                        if len(oracle_vals) == 1:
                            # For single points, use plot with marker instead of scatter
                            ax.plot(
                                oracle_vals[0],
                                student_vals[0],
                                "o",
                                color="blue",
                                markersize=8,
                                alpha=0.6,
                            )

                            # Set explicit axis limits with padding around the single point
                            padding = (
                                max(0.05, abs(oracle_vals[0]) * 0.05)
                                if oracle_vals[0] != 0
                                else 0.05
                            )
                            min_val = (
                                min(oracle_vals.min(), student_vals.min()) - padding
                            )
                            max_val = (
                                max(oracle_vals.max(), student_vals.max()) + padding
                            )
                            ax.set_xlim(min_val, max_val)
                            ax.set_ylim(min_val, max_val)
                        else:
                            # Normal scatter plot for multiple points
                            ax.scatter(
                                oracle_vals, student_vals, alpha=0.6, s=20
                            )  # Scatter plot: oracle vs student

                            # Perfect prediction line
                            min_val = min(oracle_vals.min(), student_vals.min())
                            max_val = max(oracle_vals.max(), student_vals.max())
                        ax.plot(
                            [min_val, max_val], [min_val, max_val], "r--", alpha=0.8
                        )

                        # Compute parameter-specific MSE
                        param_mse = np.mean((oracle_vals - student_vals) ** 2)
                        param_mae = np.mean(np.abs(oracle_vals - student_vals))

                        ax.set_xlabel(f"Oracle {param_name.split('.')[-1]}")
                        ax.set_ylabel(f"Student {param_name.split('.')[-1]}")
                        ax.set_title(
                            f"{param_name.split('.')[-1]}\nMSE: {param_mse:.6f}"
                        )
                        ax.grid(True, alpha=0.3)
                        ax.set_aspect("equal", adjustable="box")

                        # Add correlation coefficient
                        correlation = np.corrcoef(oracle_vals, student_vals)[0, 1]
                        ax.text(
                            0.05,
                            0.95,
                            f"r={correlation:.3f}",
                            transform=ax.transAxes,
                            bbox=dict(
                                boxstyle="round", facecolor="white", alpha=0.8
                            ),
                        )

                    # Add outputs vs targets plot in the last subplot
                    if n_params < len(axes):
                        ax_outputs = axes[n_params]

                        # Sample a subset of data for visibility
                        sample_size = min(1000, len(all_student_outputs))
                        indices = torch.randperm(len(all_student_outputs))[
                            :sample_size
                        ]

                        student_sample = all_student_outputs[indices].flatten()
                        target_sample = all_targets[indices].flatten()

                        # Create scatter plot
                        ax_outputs.scatter(
                            target_sample,
                            student_sample,
                            alpha=0.6,
                            s=2,
                            color="blue",
                        )

                        # Add perfect prediction line
                        min_val = min(target_sample.min(), student_sample.min())
                        max_val = max(target_sample.max(), student_sample.max())
                        ax_outputs.plot(
                            [min_val, max_val], [min_val, max_val], "r--", alpha=0.8
                        )

                        # Calculate and display RMSE
                        output_rmse = torch.sqrt(
                            torch.nn.functional.mse_loss(
                                all_student_outputs, all_targets
                            )
                        ).item()

                        ax_outputs.set_xlabel("Target Output")
                        ax_outputs.set_ylabel("Student Output")
                        ax_outputs.set_title(
                            f"Model Outputs vs Targets\nRMSE: {output_rmse:.6f}"
                        )
                        ax_outputs.grid(True, alpha=0.3)
                        ax_outputs.set_aspect("equal", adjustable="box")

                        # Set equal axis limits
                        margin = (max_val - min_val) * 0.05
                        ax_outputs.set_xlim(min_val - margin, max_val + margin)
                        ax_outputs.set_ylim(min_val - margin, max_val + margin)

                    # Hide unused subplots
                    for i in range(max(n_params + 1, n_params), len(axes)):
                        axes[i].set_visible(False)

                    plt.tight_layout()
                    plt.savefig(f"{result_dir}/parameter_comparison.png", dpi=200)
                    plt.show()

                    # Create a summary table
                    print("\n=== Parameter Learning Summary ===")
                    print(
                        f"{'Parameter':<20} {'Oracle Range':<15} {'Student Range':<15} {'MSE':<12} {'MAE':<12} {'Correlation':<12}"
                    )
                    print("-" * 90)

                    total_mse = 0
                    total_mae = 0
                    total_params = 0

                    for param_name in param_names:
                        oracle_vals = oracle_params[param_name]
                        student_vals = student_params[param_name]

                        oracle_range = (
                            f"[{oracle_vals.min():.3f}, {oracle_vals.max():.3f}]"
                        )
                        student_range = (
                            f"[{student_vals.min():.3f}, {student_vals.max():.3f}]"
                        )

                        param_mse = np.mean((oracle_vals - student_vals) ** 2)
                        param_mae = np.mean(np.abs(oracle_vals - student_vals))
                        correlation = np.corrcoef(oracle_vals, student_vals)[0, 1]

                        print(
                            f"{param_name.split('.')[-1]:<20} {oracle_range:<15} {student_range:<15} {param_mse:<12.6f} {param_mae:<12.6f} {correlation:<12.3f}"
                        )

                        total_mse += param_mse * len(oracle_vals)
                        total_mae += param_mae * len(oracle_vals)
                        total_params += len(oracle_vals)

                    print("-" * 90)
                    print(
                        f"{'Overall':<20} {'':<15} {'':<15} {total_mse/total_params:<12.6f} {total_mae/total_params:<12.6f} {'':<12}"
                    )

                    # Show parameter-wise relative errors
                    print("\n=== Relative Parameter Errors (%) ===")
                    for param_name in param_names:
                        oracle_vals = oracle_params[param_name]
                        student_vals = student_params[param_name]

                        # Avoid division by zero
                        relative_errors = np.where(
                            np.abs(oracle_vals) > 1e-8,
                            100
                            * np.abs(student_vals - oracle_vals)
                            / np.abs(oracle_vals),
                            0,
                        )

                        mean_rel_error = np.mean(relative_errors)
                        max_rel_error = np.max(relative_errors)

                        print(
                            f"  {param_name}: Mean {mean_rel_error:.2f}%, Max {max_rel_error:.2f}%"
                        )

    readout_noise_std = 0.02

    result_paths = []
    for spread in spreads:
        for num_train in num_trains:
            run_id = f"setting{setting}_num_train_{num_train}_spread_{spread}_seed_{seed}_noise_{readout_noise_std}"
            result_paths.append(f"closed-loop-fit/results/{run_id}/outputs.csv")

    if result_paths:
        # Create the results grid
        results_data = create_results_grid(
            result_paths,
            f"closed-loop-fit/results/sweep_results_grid_noise_{readout_noise_std}_setting{setting}.png",
        )

        # Create RMSE heatmap
        if results_data:
            create_rmse_heatmap(
                results_data,
                f"closed-loop-fit/results/rmse_heatmap_noise_{readout_noise_std}.png",
            )
    else:
        print("No results found to visualize!")
