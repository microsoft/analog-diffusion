import torch
from tqdm import tqdm
import numpy as np
import os
import pandas as pd
from models.unit_cells.aoc_cell.calibration.data import create_dataloader
import math
import matplotlib.pyplot as plt


def eval_test_loader(test_data, model, save_dir=None):
    """
    Evaluate the test loader with the model and oracle model.
    Returns the overall MSE and detailed statistics.
    """

    test_loader = create_dataloader(
        test_data,
        batch_size=512,
        shuffle=False,
        device="cuda",
    )

    total_mse = 0.0
    total_samples = 0
    all_student_outputs = []
    all_targets = []

    model.eval()

    with torch.no_grad():
        for batch_idx, test_batch in enumerate(tqdm(test_loader, desc="Testing")):
            # Compute outputs
            student_output = model(
                test_batch["alpha"],
                test_batch["beta"],
                test_batch["matrix"],
                test_batch["bias"],
            )

            # Get pre-computed targets from the dataset
            targets = test_batch["targets"]

            # Accumulate for overall statistics
            all_student_outputs.append(student_output.cpu())
            # all_oracle_outputs.append(oracle_output.cpu())
            all_targets.append(targets.cpu())

            # Compute batch MSE
            batch_mse = torch.nn.functional.mse_loss(student_output, targets)
            total_mse += batch_mse.item() * len(student_output)
            total_samples += len(student_output)

    # Concatenate all outputs for detailed analysis
    all_student_outputs = torch.cat(all_student_outputs, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # Save outputs and targets for further analysis as dictionary
    if save_dir is not None:
        os.makedirs(os.path.dirname(save_dir), exist_ok=True)
        student_outputs_np = all_student_outputs.numpy()
        targets_np = all_targets.numpy()

        # Also save a sample for visualization as CSV (first 1000 samples, flattened)
        sample_size = min(1000, len(student_outputs_np))
        indices = np.random.choice(len(student_outputs_np), sample_size, replace=False)
        sample_df = pd.DataFrame(
            {
                "student_output": student_outputs_np[indices].flatten(),
                "target": targets_np[indices].flatten(),
                "sample_idx": np.repeat(indices, student_outputs_np.shape[1]),
            }
        )
        sample_df.to_csv(os.path.join(save_dir, "outputs.csv"), index=False)
        print(f"Test outputs saved to {os.path.join(save_dir, 'outputs.csv')}")

    return (all_student_outputs, all_targets, total_samples, total_mse)


def eval_model_vs_target(model_output, targets, result_file):
    # Compute various metrics
    student_vs_targets_mse = torch.nn.functional.mse_loss(model_output, targets).item()
    rmse = math.sqrt(student_vs_targets_mse)

    print(f"Student vs Targets MSE: {student_vs_targets_mse:.6f}")
    print(f"Student vs Targets RMSE: {rmse:.6f}")

    # Compute element-wise statistics
    student_target_diff = model_output - targets
    print(f"\nElement-wise statistics (Student - Target):")
    print(f"  Mean absolute error: {student_target_diff.abs().mean().item():.6f}")
    print(f"  Max absolute error: {student_target_diff.abs().max().item():.6f}")
    print(f"  Standard deviation: {student_target_diff.std().item():.6f}")

    # Create a histogram of errors
    plt.figure(figsize=(8, 6))

    # Scatter plot of predictions vs targets (sample subset for visibility)
    sample_size = min(1000, len(model_output))
    indices = torch.randperm(len(model_output))[:sample_size]

    student_sample = model_output[indices].flatten()
    target_sample = targets[indices].flatten()

    # Calculate RMSE
    rmse = torch.sqrt(torch.nn.functional.mse_loss(model_output, targets)).item()

    plt.scatter(target_sample, student_sample.detach(), alpha=0.5, s=1)
    plt.plot(
        [target_sample.min(), target_sample.max()],
        [target_sample.min(), target_sample.max()],
        "r--",
        alpha=0.8,
    )
    plt.title(f"DT vs exp outputs (RMSE: {rmse:.6f})")
    plt.xlabel("Ground truth output")
    plt.ylabel("Trained DT output")
    plt.axis("equal")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(result_file, dpi=200)
    plt.show()
