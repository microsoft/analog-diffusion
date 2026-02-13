"""
Plotting utilities for flow matching evaluation.
"""

import os
from dataclasses import dataclass
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from tqdm import tqdm

try:
    import torchdeq.loss
except ImportError:
    torchdeq = None


# =============================================================================
# Lipschitz Analysis
# =============================================================================


@dataclass
class LipschitzResults:
    """Results from Lipschitz constant analysis."""

    timesteps: list[float]
    spectral_norm_x: list[float]
    frobenius_norm_x: list[float]
    norm_t: list[float]
    velocity_magnitude: list[float] = None  # Mean ||v|| at each timestep
    velocity_magnitude_std: list[float] = None  # Std of ||v|| at each timestep

    @property
    def avg_spectral_norm_x(self) -> float:
        return float(np.mean(self.spectral_norm_x))

    @property
    def avg_frobenius_norm_x(self) -> float:
        return float(np.mean(self.frobenius_norm_x))

    @property
    def avg_norm_t(self) -> float:
        return float(np.mean(self.norm_t))

    def to_dict(self) -> dict:
        """Convert to dictionary for YAML serialization."""
        d = {
            "timesteps": self.timesteps,
            "spectral_norm_x": self.spectral_norm_x,
            "frobenius_norm_x": self.frobenius_norm_x,
            "norm_t": self.norm_t,
            "avg_spectral_norm_x": self.avg_spectral_norm_x,
            "avg_frobenius_norm_x": self.avg_frobenius_norm_x,
            "avg_norm_t": self.avg_norm_t,
        }
        if self.velocity_magnitude is not None:
            d["velocity_magnitude"] = self.velocity_magnitude
        if self.velocity_magnitude_std is not None:
            d["velocity_magnitude_std"] = self.velocity_magnitude_std
        return d

    def save(self, path: str) -> None:
        """Save results to YAML file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "LipschitzResults":
        """Load results from YAML file."""
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(
            timesteps=data["timesteps"],
            spectral_norm_x=data["spectral_norm_x"],
            frobenius_norm_x=data["frobenius_norm_x"],
            norm_t=data["norm_t"],
            velocity_magnitude=data.get("velocity_magnitude"),
            velocity_magnitude_std=data.get("velocity_magnitude_std"),
        )


def compute_lipschitz_constants(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    vae: Optional[torch.nn.Module] = None,
    num_batches: int = 10,
    num_timesteps: int = 20,
    power_method_iters: int = 50,
) -> LipschitzResults:
    """
    Compute Lipschitz constants of a flow matching model across timesteps.

    Measures two quantities:
    - Lip(f, x): Lipschitz constant w.r.t. spatial input (for fixed-point convergence)
    - ||df/dt||: Norm of time derivative (for temporal stability)

    Lower values indicate better implicit solver convergence properties.
    Values < 1.0 suggest implicit methods should converge well.

    Args:
        model: The flow matching model (predicts velocity)
        dataloader: DataLoader providing clean samples
        device: Device to run computations on
        vae: Optional VAE for encoding images to latent space
        num_batches: Number of batches to average over
        num_timesteps: Number of timestep values to evaluate
        power_method_iters: Iterations for power method spectral norm estimation

    Returns:
        LipschitzResults containing per-timestep Lipschitz data
    """
    if torchdeq is None:
        raise ImportError("torchdeq is required for Lipschitz analysis")

    model.eval()

    # Fixed timesteps from 0 to 1
    timestep_values = torch.linspace(0, 1, num_timesteps, device=device)

    # Per-timestep accumulators
    spectral_norm_x_per_t = [[] for _ in range(num_timesteps)]
    frobenius_norm_x_per_t = [[] for _ in range(num_timesteps)]
    norm_t_per_t = [[] for _ in range(num_timesteps)]
    velocity_mag_per_t = [[] for _ in range(num_timesteps)]

    with torch.enable_grad():
        for batch_idx, batch in enumerate(
            tqdm(dataloader, total=num_batches, desc="Computing Lipschitz")
        ):
            if batch_idx >= num_batches:
                break

            # Handle different batch formats
            if isinstance(batch, dict) and "image" in batch:
                clean_samples = batch["image"].to(device)
            elif isinstance(batch, (list, tuple)):
                clean_samples = batch[0].to(device)
            else:
                clean_samples = batch.to(device)

            # Encode to latent space if VAE provided
            if vae is not None:
                with torch.no_grad():
                    clean_samples = vae.encode(clean_samples).latent_dist.sample()

            noise = torch.randn_like(clean_samples)
            batch_size = clean_samples.shape[0]

            # Compute Lipschitz for each timestep
            for t_idx, t_val in enumerate(timestep_values):
                # Create noisy samples at this timestep (OT interpolation)
                t_expanded = t_val.view(1, 1, 1, 1)
                z_t = t_expanded * clean_samples + (1 - t_expanded) * noise
                z_t = z_t.requires_grad_(True)

                # Timesteps for model (may need gradients for df/dt)
                t_batch = t_val.expand(batch_size).clone().requires_grad_(True)
                timesteps_scaled = t_batch * 1000  # Scale to [0, 1000]

                # Forward pass
                model_pred = model(z_t, timesteps_scaled).sample

                # Track velocity magnitude (mean and std across batch)
                vel_mags = model_pred.view(batch_size, -1).norm(dim=1)
                velocity_mag_per_t[t_idx].append(
                    (vel_mags.mean().item(), vel_mags.std().item())
                )

                # 1. Frobenius norm of Jacobian w.r.t. x
                jac_frob = torchdeq.loss.jac_reg(model_pred, z_t, create_graph=False)
                frobenius_norm_x_per_t[t_idx].append(jac_frob.item())

                # 2. Spectral norm w.r.t. x via power method
                _, spectral = torchdeq.loss.power_method(
                    model_pred, z_t, n_iters=power_method_iters
                )
                spectral_norm_x_per_t[t_idx].append(spectral.mean().item())

                # 3. df/dt norm (need fresh forward pass since graph was consumed)
                z_t_new = z_t.detach().requires_grad_(True)
                t_batch_new = t_val.expand(batch_size).clone().requires_grad_(True)
                model_pred_new = model(z_t_new, t_batch_new * 1000).sample

                # Use random projection to estimate ||df/dt||_F
                v = torch.randn_like(model_pred_new)
                (vjp,) = torch.autograd.grad(
                    model_pred_new,
                    t_batch_new,
                    grad_outputs=v,
                    retain_graph=False,
                    create_graph=False,
                )
                norm_t = vjp.abs().mean().item()
                norm_t_per_t[t_idx].append(norm_t)

            # Clear GPU memory
            torch.cuda.empty_cache()

    model.train()

    # Average over all batches
    return LipschitzResults(
        timesteps=timestep_values.cpu().numpy().tolist(),
        spectral_norm_x=[float(np.mean(vals)) for vals in spectral_norm_x_per_t],
        frobenius_norm_x=[float(np.mean(vals)) for vals in frobenius_norm_x_per_t],
        norm_t=[float(np.mean(vals)) for vals in norm_t_per_t],
        velocity_magnitude=[
            float(np.mean([v[0] for v in vals])) for vals in velocity_mag_per_t
        ],
        velocity_magnitude_std=[
            float(np.mean([v[1] for v in vals])) for vals in velocity_mag_per_t
        ],
    )


def plot_lipschitz_results(
    results: LipschitzResults,
    save_path: Optional[str] = None,
    title_suffix: str = "",
) -> plt.Figure:
    """
    Create visualization of Lipschitz constants across timesteps.

    Args:
        results: LipschitzResults from compute_lipschitz_constants
        save_path: Optional path to save the figure
        title_suffix: Optional suffix for plot titles (e.g., checkpoint name)

    Returns:
        matplotlib Figure object
    """
    has_velocity = results.velocity_magnitude is not None
    ncols = 3 if has_velocity else 2
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 5))

    t = results.timesteps

    # Left: Lipschitz w.r.t. x (spatial)
    ax1 = axes[0]
    ax1.plot(
        t,
        results.spectral_norm_x,
        "b-o",
        label=f"Spectral Norm (avg={results.avg_spectral_norm_x:.3f})",
        linewidth=2,
        markersize=5,
    )
    ax1.plot(
        t,
        results.frobenius_norm_x,
        "r--s",
        label=f"Frobenius Norm (avg={results.avg_frobenius_norm_x:.3f})",
        linewidth=2,
        markersize=4,
        alpha=0.7,
    )
    ax1.axhline(y=1.0, color="green", linestyle=":", linewidth=2, label="Threshold=1.0")
    ax1.set_xlabel("Timestep t", fontsize=11)
    ax1.set_ylabel("Jacobian Norm", fontsize=11)
    ax1.set_title(f"Lip(f, x) - Spatial Lipschitz{title_suffix}", fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 1)

    # Middle: df/dt norm (temporal)
    ax2 = axes[1]
    ax2.plot(
        t,
        results.norm_t,
        "g-^",
        label=f"||df/dt|| (avg={results.avg_norm_t:.3f})",
        linewidth=2,
        markersize=5,
    )
    ax2.set_xlabel("Timestep t", fontsize=11)
    ax2.set_ylabel("||df/dt||", fontsize=11)
    ax2.set_title(f"Time Derivative Norm{title_suffix}", fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 1)

    # Right: Velocity magnitude (if available)
    if has_velocity:
        ax3 = axes[2]
        vel_mag = np.array(results.velocity_magnitude)
        ratio = vel_mag[-1] / (vel_mag[0] + 1e-8)
        ax3.plot(
            t,
            vel_mag,
            "m-o",
            label=f"||v|| (ratio t=1/t=0: {ratio:.2f}x)",
            linewidth=2,
            markersize=5,
        )
        # Add std band if available
        if results.velocity_magnitude_std is not None:
            vel_std = np.array(results.velocity_magnitude_std)
            ax3.fill_between(
                t,
                vel_mag - vel_std,
                vel_mag + vel_std,
                alpha=0.3,
                color="m",
                label="±1 std",
            )
        ax3.set_xlabel("Timestep t", fontsize=11)
        ax3.set_ylabel("||v(x_t, t)||", fontsize=11)
        ax3.set_title(f"Velocity Magnitude{title_suffix}", fontsize=12)
        ax3.legend(fontsize=9)
        ax3.grid(True, alpha=0.3)
        ax3.set_xlim(0, 1)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Lipschitz plot saved to: {save_path}")

    return fig


def analyze_lipschitz(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    save_dir: str,
    vae: Optional[torch.nn.Module] = None,
    num_batches: int = 10,
    num_timesteps: int = 20,
    checkpoint_name: str = "",
    skip_existing: bool = True,
) -> LipschitzResults:
    """
    Full Lipschitz analysis pipeline: compute, save, and plot.

    This is the main entry point for Lipschitz analysis in eval.py.

    Args:
        model: The flow matching model
        dataloader: DataLoader providing samples
        device: Device to run on
        save_dir: Directory to save results and plots
        vae: Optional VAE for latent space models
        num_batches: Number of batches to average over
        num_timesteps: Number of timestep values to evaluate
        checkpoint_name: Name for file naming (e.g., "checkpoint_050000")
        skip_existing: Skip if results already exist

    Returns:
        LipschitzResults object
    """
    os.makedirs(save_dir, exist_ok=True)

    # File paths
    suffix = f"_{checkpoint_name}" if checkpoint_name else ""
    data_path = os.path.join(save_dir, f"lipschitz_data{suffix}.yaml")
    plot_path = os.path.join(save_dir, f"lipschitz_plot{suffix}.png")

    # Check for existing results
    if skip_existing and os.path.exists(data_path):
        print(f"Loading existing Lipschitz analysis from: {data_path}")
        results = LipschitzResults.load(data_path)
    else:
        # Compute Lipschitz constants
        print(f"Computing Lipschitz constants over {num_batches} batches...")
        results = compute_lipschitz_constants(
            model=model,
            dataloader=dataloader,
            device=device,
            vae=vae,
            num_batches=num_batches,
            num_timesteps=num_timesteps,
        )

        # Save data
        results.save(data_path)
        print(f"Lipschitz data saved to: {data_path}")

    # Create and save plot
    title_suffix = f" ({checkpoint_name})" if checkpoint_name else ""
    fig = plot_lipschitz_results(
        results, save_path=plot_path, title_suffix=title_suffix
    )
    plt.close(fig)

    # Print summary
    print("\n" + "=" * 50)
    print("Lipschitz Analysis Summary")
    print("=" * 50)
    print(f"Lip(f, x) - Spectral Norm:  {results.avg_spectral_norm_x:.4f}")
    print(f"Lip(f, x) - Frobenius Norm: {results.avg_frobenius_norm_x:.4f}")
    print(f"||df/dt|| - Time Norm:      {results.avg_norm_t:.4f}")
    if results.velocity_magnitude is not None:
        ratio = results.velocity_magnitude[-1] / (results.velocity_magnitude[0] + 1e-8)
        print(f"||v|| ratio (t=1/t=0):      {ratio:.2f}x")
    print("=" * 50)
    print("Values < 1.0 suggest good implicit solver convergence")
    print("=" * 50 + "\n")

    return results


# =============================================================================
# Sampler Comparison Visualization
# =============================================================================


def plot_sampler_comparison(
    experiment_dir: str,
    checkpoint_name: str,
    num_steps_list: list[int],
    explicit_sampler: str = "euler",
    implicit_sampler: str = "implicit_broyden",
    max_iters_list: list[int] = [5, 100],
    num_samples: int = 8,
    save_path: Optional[str] = None,
    show_metrics: bool = True,
    config_name: Optional[str] = None,
) -> plt.Figure:
    """
    Create a qualitative comparison grid of samples from explicit vs implicit samplers.

    Creates a grid where:
    - Rows: different num_steps values
    - Columns: explicit sampler | implicit (5 iters) | implicit (100 iters)
    - Each cell shows a small grid of samples with metrics below

    Args:
        experiment_dir: Path to experiment directory (e.g., checkpoint_dir/eval)
        checkpoint_name: Name of checkpoint subdirectory (e.g., "checkpoint_050000")
        num_steps_list: List of step counts to compare
        explicit_sampler: Name of explicit sampler (default: "euler")
        implicit_sampler: Base name of implicit sampler (default: "implicit_broyden")
        max_iters_list: List of max_iter values for implicit sampler
        num_samples: Number of samples to show per cell (will be arranged in sqrt grid)
        save_path: Optional path to save the figure
        show_metrics: Whether to show FID/KID/IS metrics below each cell

    Returns:
        matplotlib Figure object
    """
    import json

    samples_dir = os.path.join(experiment_dir, checkpoint_name, "samples_pt")
    results_path = os.path.join(experiment_dir, checkpoint_name, "results.json")

    if not os.path.exists(samples_dir):
        raise FileNotFoundError(f"Samples directory not found: {samples_dir}")

    # Load metrics from results.json
    metrics_lookup = {}
    num_samples_used = None
    if show_metrics and os.path.exists(results_path):
        with open(results_path, "r") as f:
            results = json.load(f)
        for exp in results.get("experiments", []):
            config = exp.get("config", {})
            metrics = exp.get("metrics", {})
            if metrics:
                # Build key: (sampler, num_steps, max_iters or None)
                sampler = config.get("sampler")
                steps = config.get("num_steps")
                max_iters = config.get("max_iters")  # None for explicit samplers
                key = (sampler, steps, max_iters)
                metrics_lookup[key] = metrics
                if num_samples_used is None:
                    num_samples_used = metrics.get("num_samples")

    # Build list of configurations to compare
    # Format: (display_name, npz_filename)
    configs = [(explicit_sampler.capitalize(), explicit_sampler, None)]
    for max_iter in max_iters_list:
        display_name = (
            f"{implicit_sampler.replace('_', ' ').title()} ({max_iter} iters)"
        )
        configs.append((display_name, implicit_sampler, max_iter))

    # Rows = sampler configs, Columns = num_steps
    num_rows = len(configs)
    num_cols = len(num_steps_list)

    # Calculate grid size for samples within each cell
    grid_size = int(np.ceil(np.sqrt(num_samples)))
    sample_grid_shape = (grid_size, grid_size)

    # Create figure - add extra height for metrics text if showing
    fig_height = 4.5 * num_rows if show_metrics else 4 * num_rows
    fig, axes = plt.subplots(
        num_rows,
        num_cols,
        figsize=(4 * num_cols, fig_height),
        squeeze=False,
    )

    for row_idx, (display_name, sampler, max_iter) in enumerate(configs):
        for col_idx, num_steps in enumerate(num_steps_list):
            ax = axes[row_idx, col_idx]

            # Build filename
            if max_iter is not None:
                pt_name = f"{sampler}_steps{num_steps}_iters{max_iter}.pt"
            else:
                pt_name = f"{sampler}_steps{num_steps}.pt"

            pt_path = os.path.join(samples_dir, pt_name)

            if os.path.exists(pt_path):
                # Load samples (saved as half precision torch tensor)
                samples = (
                    torch.load(pt_path, weights_only=True).float().numpy()[:num_samples]
                )  # Shape: (N, C, H, W)

                # Create grid image
                grid_image = _make_image_grid(samples, grid_size, grid_size)
                ax.imshow(grid_image)
                ax.set_xticks([])
                ax.set_yticks([])

                # Add metrics text below image
                if show_metrics:
                    key = (sampler, num_steps, max_iter)
                    metrics = metrics_lookup.get(key, {})
                    fid = metrics.get("fid")
                    kid = metrics.get("kid_mean")
                    is_mean = metrics.get("is_mean")
                    n_samples = metrics.get("num_samples")

                    metrics_text = []
                    if fid is not None:
                        metrics_text.append(f"FID: {fid:.1f}")
                    if kid is not None:
                        metrics_text.append(f"KID: {kid*1000:.2f}×10⁻³")
                    if is_mean is not None:
                        metrics_text.append(f"IS: {is_mean:.1f}")
                    if n_samples is not None:
                        metrics_text.append(f"(n={n_samples})")

                    if metrics_text:
                        ax.set_xlabel("\n".join(metrics_text), fontsize=8, labelpad=2)
            else:
                ax.text(
                    0.5,
                    0.5,
                    f"Not found:\n{pt_name}",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=9,
                    color="red",
                )
                ax.set_xticks([])
                ax.set_yticks([])

            # Add labels
            if row_idx == 0:
                ax.set_title(f"{num_steps} steps", fontsize=11, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(display_name, fontsize=11, fontweight="bold")

    plt.tight_layout()

    # Build title with config name and checkpoint
    if config_name:
        title = f"{config_name} - {checkpoint_name}"
    else:
        title = f"Sampler Comparison: {checkpoint_name}"

    fig.suptitle(
        title,
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Sampler comparison saved to: {save_path}")

    return fig


def _make_image_grid(
    images: np.ndarray, nrow: int, ncol: int, padding: int = 2
) -> np.ndarray:
    """
    Arrange images into a grid.

    Args:
        images: Array of shape (N, C, H, W) with values in [0, 1]
        nrow: Number of rows in the grid
        ncol: Number of columns in the grid
        padding: Padding between images in pixels

    Returns:
        Grid image as numpy array of shape (H', W', C) for display
    """
    n, c, h, w = images.shape
    n_images = min(n, nrow * ncol)

    # Pad images array if needed
    if n_images < nrow * ncol:
        pad_images = np.ones((nrow * ncol - n_images, c, h, w), dtype=images.dtype)
        images = np.concatenate([images[:n_images], pad_images], axis=0)

    # Create grid
    grid_h = nrow * h + (nrow - 1) * padding
    grid_w = ncol * w + (ncol - 1) * padding
    grid = np.ones((c, grid_h, grid_w), dtype=images.dtype)

    for idx in range(nrow * ncol):
        i = idx // ncol
        j = idx % ncol
        y_start = i * (h + padding)
        x_start = j * (w + padding)
        grid[:, y_start : y_start + h, x_start : x_start + w] = images[idx]

    # Convert from (C, H, W) to (H, W, C) for matplotlib
    grid = np.transpose(grid, (1, 2, 0))

    # Clip to valid range
    grid = np.clip(grid, 0, 1)

    return grid


def plot_fid_vs_steps(
    experiment_dir: str,
    checkpoint_name: str,
    save_path: Optional[str] = None,
    title_suffix: str = "",
) -> plt.Figure:
    """
    Plot FID score vs number of integration steps for all evaluated samplers.

    Reads results from the experiment's results.json and creates a line plot
    showing FID vs steps for each sampler configuration.

    Args:
        experiment_dir: Path to experiment directory (e.g., checkpoint_dir/eval)
        checkpoint_name: Name of checkpoint subdirectory (e.g., "checkpoint_050000")
        save_path: Optional path to save the figure
        title_suffix: Optional suffix for plot title

    Returns:
        matplotlib Figure object
    """
    import json
    from collections import defaultdict

    results_path = os.path.join(experiment_dir, checkpoint_name, "results.json")

    if not os.path.exists(results_path):
        raise FileNotFoundError(f"Results file not found: {results_path}")

    with open(results_path, "r") as f:
        results = json.load(f)

    # Organize data by sampler configuration
    # Key: (sampler_name, max_iters or None) -> {num_steps: fid}
    sampler_data = defaultdict(dict)

    for exp in results.get("experiments", []):
        config = exp.get("config", {})
        metrics = exp.get("metrics", {})

        if not metrics or metrics.get("fid") is None:
            continue

        sampler = config.get("sampler")
        num_steps = config.get("num_steps")
        max_iters = config.get("max_iters")  # None for explicit samplers
        fid = metrics.get("fid")

        if sampler and num_steps and fid is not None:
            key = (sampler, max_iters)
            sampler_data[key][num_steps] = fid

    if not sampler_data:
        raise ValueError("No FID data found in results")

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))

    # Define colors and markers for different samplers
    color_cycle = plt.cm.tab10.colors
    marker_styles = ["o", "s", "^", "D", "v", "<", ">", "p", "h", "*"]

    # Sort samplers: explicit first, then implicit by name
    sorted_keys = sorted(
        sampler_data.keys(),
        key=lambda k: (k[1] is not None, k[0], k[1] if k[1] else 0),
    )

    for idx, (sampler, max_iters) in enumerate(sorted_keys):
        data = sampler_data[(sampler, max_iters)]

        # Sort by number of steps
        steps = sorted(data.keys())
        fids = [data[s] for s in steps]

        # Build label
        if max_iters is not None:
            label = f"{sampler} (iters={max_iters})"
        else:
            label = sampler

        color = color_cycle[idx % len(color_cycle)]
        marker = marker_styles[idx % len(marker_styles)]

        ax.plot(
            steps,
            fids,
            marker=marker,
            color=color,
            label=label,
            linewidth=2,
            markersize=8,
        )

    ax.set_xlabel("Number of Integration Steps", fontsize=12)
    ax.set_ylabel("FID Score", fontsize=12)

    title = f"FID vs Integration Steps{title_suffix}"
    ax.set_title(title, fontsize=14, fontweight="bold")

    ax.legend(fontsize=10, loc="best")
    ax.grid(True, alpha=0.3)

    # Use log scale for x-axis if steps span a wide range
    all_steps = set()
    for data in sampler_data.values():
        all_steps.update(data.keys())
    if max(all_steps) / min(all_steps) >= 4:
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(all_steps))
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"FID vs steps plot saved to: {save_path}")

    return fig


def compare_samplers_from_eval(
    experiment_dir: str,
    checkpoint_name: str,
    num_steps_list: Optional[list[int]] = None,
    explicit_sampler: str = "euler",
    implicit_sampler: str = "implicit_broyden",
    max_iters_list: list[int] = [5, 100],
    num_samples: int = 16,
    save_dir: Optional[str] = None,
) -> None:
    """
    Generate sampler comparison visualization from eval.py results.

    This is a convenience wrapper that auto-detects available step counts
    and saves the comparison plot to the experiment directory.

    Args:
        experiment_dir: Path to experiment directory
        checkpoint_name: Checkpoint subdirectory name
        num_steps_list: List of step counts (auto-detected if None)
        explicit_sampler: Explicit sampler name
        implicit_sampler: Implicit sampler base name
        max_iters_list: Max iter values to compare
        num_samples: Number of samples per cell
        save_dir: Directory to save the plot (defaults to experiment_dir/checkpoint_name)
    """
    samples_dir = os.path.join(experiment_dir, checkpoint_name, "samples_pt")

    # Auto-detect available step counts if not specified
    if num_steps_list is None:
        num_steps_list = []
        if os.path.exists(samples_dir):
            for f in os.listdir(samples_dir):
                if f.startswith(explicit_sampler) and f.endswith(".pt"):
                    # Parse steps from filename like "euler_steps4.pt"
                    try:
                        steps_part = f.split("_steps")[1].split("_")[0].split(".")[0]
                        num_steps_list.append(int(steps_part))
                    except (IndexError, ValueError):
                        continue
        num_steps_list = sorted(set(num_steps_list))
        print(f"Auto-detected step counts: {num_steps_list}")

    if not num_steps_list:
        print("No samples found to compare")
        return

    # Determine save path
    if save_dir is None:
        save_dir = os.path.join(experiment_dir, checkpoint_name)
    save_path = os.path.join(save_dir, "sampler_comparison.png")

    # Extract config name from experiment_dir (parent of eval directory)
    # Handle nested configs like afhq_dit-b/4_bs32_uniform
    from pathlib import Path

    exp_path = Path(experiment_dir)
    if exp_path.name in ("eval", "eval_debug"):
        config_parent = exp_path.parent.name
        config_grandparent = exp_path.parent.parent.name
        # Only include grandparent if it's not a generic name like "models"
        if config_grandparent.lower() in ("models", "checkpoints", "blob"):
            config_name = config_parent
        else:
            config_name = f"{config_grandparent}/{config_parent}"
    else:
        config_name = exp_path.name

    fig = plot_sampler_comparison(
        experiment_dir=experiment_dir,
        checkpoint_name=checkpoint_name,
        num_steps_list=num_steps_list,
        explicit_sampler=explicit_sampler,
        implicit_sampler=implicit_sampler,
        max_iters_list=max_iters_list,
        num_samples=num_samples,
        save_path=save_path,
        config_name=config_name,
    )
    plt.close(fig)
