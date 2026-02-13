import torch
import yaml
import matplotlib.pyplot as plt
import numpy as np
import wandb
import os
from tqdm import tqdm

import torchdeq

from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.inception import InceptionScore
from torchmetrics.image.kid import KernelInceptionDistance

from adm.utils.precision_recall import PrecisionRecallInception

from adm.inverse_problems.pipelines.pipeline_unconditional import (
    FlowDiffPipeline,
)
from adm.utils.data_utils.get_dataset import get_dataset
from adm.utils.utils import make_grid
from adm.utils.utils import get_save_path


import copy

from adm.schedulers.load_scheduler import get_scheduler


def make_yaml_safe(obj):
    """Recursively convert an object to a YAML-safe format.

    Converts non-serializable objects (functions, classes, etc.) to their string representation.
    """
    if obj is None:
        return None
    elif isinstance(obj, (str, int, float, bool)):
        return obj
    elif isinstance(obj, dict):
        return {k: make_yaml_safe(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [make_yaml_safe(item) for item in obj]
    elif callable(obj):
        # Functions, classes, methods
        return f"<{type(obj).__name__}: {getattr(obj, '__name__', str(obj))}>"
    elif hasattr(obj, "__dict__"):
        # Objects with __dict__ - try to serialize their attributes
        return f"<{type(obj).__name__}>"
    else:
        # Try to convert to string as last resort
        try:
            return str(obj)
        except:
            return f"<non-serializable: {type(obj).__name__}>"


from adm.schedulers.scheduling_flow_matching import FlowMatchingScheduler

from adm.models.eval_model import eval_model


def compute_jacobian_regularization(
    model,
    vae,
    dataloader,
    device,
    save_dir,
    config,
    num_batches=10,
):
    """
    Compute the Jacobian regularization term to predict if implicit methods will work.

    Computes Lipschitz constants with respect to:
    - x (spatial input): Important for fixed-point convergence
    - t (time): Important for stability across timesteps
    - Total: Combined Lipschitz constant over (x, t) joint space

    Lower values indicate better fixed-point convergence properties.
    Values < 1.0 suggest implicit methods should converge well.

    Args:
        model: The model to evaluate
        vae: VAE model (can be None)
        dataloader: DataLoader for the dataset
        device: Device to run on
        save_dir: Directory to save results
        config: Config object containing wandb.restore_step
        num_batches: Number of batches to average over

    Returns:
        Tuple of (avg_jac_reg, avg_spectral_norm)
    """
    model.eval()
    jac_reg_values = []
    spectral_norm_values = []

    # Check if already evaluated for this restore_step
    restore_step = config.wandb.restore_step
    plot_path = os.path.join(save_dir, f"lipschitz_vs_timestep_step_{restore_step}.png")
    # if os.path.exists(plot_path):
    #     print(
    #         f"Lipschitz analysis already computed for step {restore_step}, skipping..."
    #     )
    #     return None, None

    with torch.enable_grad():
        # Use fixed timesteps from 0 to 1
        timestep_values = torch.linspace(0, 1, 20, device=device)
        num_timesteps = len(timestep_values)

        # Initialize per-timestep accumulators for x, t, and total
        jac_reg_x_per_timestep = [[] for _ in range(num_timesteps)]
        spectral_norm_x_per_timestep = [[] for _ in range(num_timesteps)]
        jac_reg_t_per_timestep = [[] for _ in range(num_timesteps)]
        spectral_norm_t_per_timestep = [[] for _ in range(num_timesteps)]

        # Process multiple batches
        for batch_idx, batch in enumerate(
            tqdm(dataloader, total=num_batches, desc="Computing Lipschitz")
        ):
            if batch_idx >= num_batches:
                break

            if isinstance(batch, dict) and "image" in batch:
                clean_samples = batch["image"].to(device)
            else:
                clean_samples = batch.to(device)

            if vae is not None:
                with torch.no_grad():
                    clean_samples = vae.encode(clean_samples).latent_dist.sample()

            noise = torch.randn_like(clean_samples)
            bs = clean_samples.shape[0]

            # Compute Lipschitz for each timestep
            for t_idx, t_val in enumerate(timestep_values):
                # Create timesteps tensor that requires gradients
                timesteps = t_val.expand(bs).clone().requires_grad_(True)

                # Create noisy samples at this timestep
                t_expanded = t_val.view(1, 1, 1, 1)
                noisy_samples = t_expanded * clean_samples + (1 - t_expanded) * noise
                noisy_samples = noisy_samples.requires_grad_(True)

                # Forward pass
                model_pred = eval_model(model, noisy_samples, timesteps, None)

                # Compute Jacobian Frobenius norm w.r.t. x (retain_graph=True to allow t gradient)
                jac_reg_x = torchdeq.loss.jac_reg(
                    model_pred, noisy_samples, create_graph=False
                )
                jac_reg_x_per_timestep[t_idx].append(jac_reg_x.item())

                # Compute spectral norm w.r.t. x via power method (retain graph for t gradient)
                spectral_norm_x = torchdeq.loss.power_method(
                    model_pred, noisy_samples, n_iters=50
                )
                spectral_norm_x_per_timestep[t_idx].append(
                    spectral_norm_x[1].mean().item()
                )

                # Need to eval model again because graph has been released
                model_pred = eval_model(model, noisy_samples, timesteps, None)

                # Compute Jacobian norm w.r.t. t using autograd with randomized estimation
                # Since t is scalar per sample and output is [B, C, H, W], df/dt is [B, C, H, W]
                # We use random projection to estimate ||df/dt||_F efficiently
                # E[|v^T @ (df/dt)|^2] = ||df/dt||_F^2 for v ~ N(0, I)
                v = torch.randn_like(model_pred)
                # Compute v^T @ (df/dt) for each sample
                vjp = torch.autograd.grad(
                    model_pred,
                    timesteps,
                    grad_outputs=v,
                    retain_graph=False,
                    create_graph=False,
                )[
                    0
                ]  # Shape: [B]
                # ||df/dt||_F ≈ |v^T @ (df/dt)| (unbiased estimate)
                jac_reg_t = vjp.abs().mean().item()
                jac_reg_t_per_timestep[t_idx].append(jac_reg_t)

                # For spectral norm w.r.t. t, since t is scalar per sample,
                # the "spectral norm" equals the Frobenius norm (it's a vector, not a matrix)
                spectral_norm_t_per_timestep[t_idx].append(jac_reg_t)

                # Free memory
                del model_pred, noisy_samples, timesteps
                del jac_reg_x, spectral_norm_x, v, vjp

            # Clear cache after each batch
            torch.cuda.empty_cache()

        # Average over all batches for each timestep
        jac_reg_x_values = [np.mean(vals) for vals in jac_reg_x_per_timestep]
        spectral_norm_x_values = [
            np.mean(vals) for vals in spectral_norm_x_per_timestep
        ]
        jac_reg_t_values = [np.mean(vals) for vals in jac_reg_t_per_timestep]
        spectral_norm_t_values = [
            np.mean(vals) for vals in spectral_norm_t_per_timestep
        ]

        timestep_list = timestep_values.cpu().numpy().tolist()

        num_batches_used = (
            len(jac_reg_x_per_timestep[0]) if jac_reg_x_per_timestep[0] else 0
        )
        print(f"Computed Lipschitz over {num_batches_used} batches per timestep")

    model.train()

    avg_jac_reg_x = np.mean(jac_reg_x_values) if jac_reg_x_values else 0.0
    avg_spectral_norm_x = (
        np.mean(spectral_norm_x_values) if spectral_norm_x_values else 0.0
    )
    avg_jac_reg_t = np.mean(jac_reg_t_values) if jac_reg_t_values else 0.0
    avg_spectral_norm_t = (
        np.mean(spectral_norm_t_values) if spectral_norm_t_values else 0.0
    )

    # Create Lipschitz vs timestep plot with separate subplots for x and t
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left plot: Lipschitz w.r.t. x (both spectral and Frobenius norms)
    ax1 = axes[0]
    ax1.plot(
        timestep_list,
        spectral_norm_x_values,
        "b-o",
        label="Spectral Norm (Lipschitz)",
        linewidth=2,
        markersize=6,
    )
    ax1.plot(
        timestep_list,
        jac_reg_x_values,
        "r--s",
        label="Frobenius Norm (Upper Bound)",
        linewidth=2,
        markersize=5,
        alpha=0.7,
    )
    ax1.axhline(
        y=1.0,
        color="green",
        linestyle=":",
        linewidth=2,
        label="Convergence Threshold (1.0)",
    )
    ax1.set_xlabel("Timestep t", fontsize=12)
    ax1.set_ylabel("Jacobian Norm", fontsize=12)
    ax1.set_title(
        "Lip(f, x) - Spatial Lipschitz vs Timestep", fontsize=14, fontweight="bold"
    )
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 1)

    # Right plot: Lipschitz w.r.t. t (time derivative norm)
    ax2 = axes[1]
    ax2.plot(
        timestep_list,
        spectral_norm_t_values,
        "g-^",
        label="||df/dt|| (Time Derivative Norm)",
        linewidth=2,
        markersize=6,
    )
    ax2.set_xlabel("Timestep t", fontsize=12)
    ax2.set_ylabel("||df/dt||", fontsize=12)
    ax2.set_title(
        "Lip(f, t) - Time Derivative Norm vs Timestep", fontsize=14, fontweight="bold"
    )
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 1)

    plt.tight_layout()

    # Save plot
    plot_path = os.path.join(
        save_dir, f"lipschitz_vs_timestep_step_{config.wandb.restore_step}.png"
    )
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"Lipschitz plot saved to: {plot_path}")

    # Save data for later access (YAML for readability)
    lipschitz_data = {
        "timesteps": timestep_list,
        "spectral_norm_x": [float(v) for v in spectral_norm_x_values],
        "frobenius_norm_x": [float(v) for v in jac_reg_x_values],
        "norm_t": [float(v) for v in spectral_norm_t_values],
        "avg_spectral_norm_x": float(avg_spectral_norm_x),
        "avg_frobenius_norm_x": float(avg_jac_reg_x),
        "avg_norm_t": float(avg_spectral_norm_t),
    }
    data_path = os.path.join(
        save_dir, f"lipschitz_data_step_{config.wandb.restore_step}.yaml"
    )
    with open(data_path, "w") as f:
        yaml.dump(lipschitz_data, f, default_flow_style=False, indent=2)
    print(f"Lipschitz data saved to: {data_path}")

    # Log plot to wandb
    wandb.log({"eval/lipschitz_vs_timestep": wandb.Image(fig)})
    plt.close(fig)

    print(f"\n{'='*60}")
    print(f"Lipschitz Analysis")
    print(f"{'='*60}")
    print(f"With respect to x (spatial):")
    print(f"  Frobenius norm (upper bound): {avg_jac_reg_x:.6f}")
    print(f"  Spectral norm (Lipschitz):    {avg_spectral_norm_x:.6f}")
    print(f"With respect to t (time):")
    print(f"  Frobenius norm (upper bound): {avg_jac_reg_t:.6f}")
    print(f"  Spectral norm (Lipschitz):    {avg_spectral_norm_t:.6f}")
    print(f"{'='*60}")
    print(f"Interpretation: Lower values indicate better fixed-point convergence")
    print(f"Values < 1.0 suggest implicit methods should converge well")
    print(f"{'='*60}\n")

    return avg_jac_reg_x, avg_spectral_norm_x


def evaluate_schedulers(
    config,
    model,
    vae,
    scheduler_configs,  # List of scheduler config dicts (not initialized schedulers)
    num_inference_steps,
    names,
    num_batches=None,
    max_iters=None,  # List of max_iter values to sweep for implicit schedulers
    num_lipschitz_batches=0,
    skip_existing=True,  # Skip evaluations where metrics already exist with same num_samples
):
    """
    Evaluate different scheduler configurations across inference steps and max_iter values.

    Args:
        config: Main config object
        model: The model to evaluate
        vae: VAE model (can be None)
        scheduler_configs: List of scheduler config dicts (will be passed to get_scheduler)
        num_inference_steps: List of step counts to evaluate
        names: List of names for each scheduler config
        num_batches: Number of batches to use for evaluation
        max_iters: List of max_iter values to sweep for implicit schedulers
        skip_existing: If True, skip evaluations where metrics file exists with same num_samples
    """
    config.data.update({"latent": False})
    try:
        data, datashape = get_dataset(**config.data, train=False, preprocessed=True)
        print("Successfully loaded preprocessed dataset for evaluation.")
    except Exception as e:
        data, datashape = get_dataset(**config.data, train=False)
        print("Loaded raw dataset for evaluation.")
    dataloader = torch.utils.data.DataLoader(
        data, batch_size=config.trainer.eval_batch_size, shuffle=False
    )

    # Set up save directories upfront
    save_dir = os.path.join(get_save_path(config), "results")
    os.makedirs(save_dir, exist_ok=True)
    metrics_dir = os.path.join(save_dir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    images_dir = os.path.join(save_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    if num_lipschitz_batches > 0:
        # Compute Jacobian regularization to predict if implicit methods will work
        jac_reg_value = compute_jacobian_regularization(
            model=model,
            vae=vae,
            dataloader=dataloader,
            device=model.device,
            save_dir=save_dir,
            config=config,
            num_batches=min(num_lipschitz_batches, len(dataloader)),
        )

    # Default max_iters if not provided (only one value)
    if max_iters is None:
        max_iters = [None]  # Will use scheduler's default

    # Calculate expected num_samples for skip check
    if num_batches is None:
        expected_num_samples = len(dataloader.dataset)
    else:
        expected_num_samples = min(
            num_batches * dataloader.batch_size, len(dataloader.dataset)
        )

    # Check which evaluations need to be run
    evaluations_to_run = []
    all_evaluation_configs = (
        []
    )  # Track all (config_name, steps) pairs we're considering
    for idx, (scheduler_config, name) in enumerate(zip(scheduler_configs, names)):
        is_implicit = "implicit" in name.lower() or "crank" in name.lower()
        iter_values = max_iters if is_implicit else [None]

        for max_iter in iter_values:
            if max_iter is not None and is_implicit:
                config_name = f"{name}_maxiter{max_iter}"
            else:
                config_name = name

            for steps in num_inference_steps:
                all_evaluation_configs.append((config_name, steps))
                filename = f"{config_name}_{steps}_steps.yaml"
                metrics_path = os.path.join(metrics_dir, filename)

                should_run = True
                if skip_existing and os.path.exists(metrics_path):
                    try:
                        with open(metrics_path, "r") as f:
                            existing_metrics = yaml.safe_load(f)
                        if existing_metrics.get("num_samples") >= expected_num_samples:
                            print(
                                f"Skipping {config_name} with {steps} steps - already evaluated with {expected_num_samples} samples"
                            )
                            should_run = False
                        else:
                            print(
                                f"Re-running {config_name} with {steps} steps - num_samples changed ({existing_metrics.get('num_samples')} -> {expected_num_samples})"
                            )
                    except Exception as e:
                        print(
                            f"Could not read existing metrics for {config_name} with {steps} steps, will re-run: {e}"
                        )

                if should_run:
                    evaluations_to_run.append(
                        (
                            idx,
                            scheduler_config,
                            name,
                            max_iter,
                            steps,
                            config_name,
                            is_implicit,
                        )
                    )

    print(
        f"\n{len(evaluations_to_run)} evaluations to run out of {len(scheduler_configs) * len(num_inference_steps) * len(max_iters)} total"
    )

    # Precompute real image features only if we have evaluations to run
    precomputed_metrics = None
    num_real_samples = None
    if evaluations_to_run:
        print("=" * 60)
        print("PRECOMPUTING REAL IMAGE FEATURES (one-time operation)")
        print("=" * 60)
        precomputed_metrics, num_real_samples = precompute_real_features(
            dataloader=dataloader,
            device=model.device,
            num_batches=num_batches,
        )
        print(f"Precomputed features for {num_real_samples} real images")
        print("=" * 60)

    # Load existing results only for the evaluations we considered
    results = {}
    for config_name, steps in all_evaluation_configs:
        filename = f"{config_name}_{steps}_steps.yaml"
        metrics_path = os.path.join(metrics_dir, filename)
        if os.path.exists(metrics_path):
            try:
                with open(metrics_path, "r") as f:
                    metrics = yaml.safe_load(f)
                if metrics:
                    step_key = f"{steps}_steps"
                    if config_name not in results:
                        results[config_name] = {}
                    results[config_name][step_key] = metrics
            except Exception as e:
                print(f"Warning: Could not load {filename}: {e}")

    results_images = {}
    results_traces = {}

    # Group evaluations by scheduler config to avoid recreating pipelines
    current_pipeline = None
    current_config_name_base = None

    for (
        idx,
        scheduler_config,
        name,
        max_iter,
        steps,
        config_name,
        is_implicit,
    ) in evaluations_to_run:
        # Create a fresh copy of the scheduler config
        current_config = copy.deepcopy(scheduler_config)

        # Update max_iter in the config if specified
        if max_iter is not None and is_implicit:
            if (
                "fp_solver" in current_config
                and current_config["fp_solver"] is not None
            ):
                if "args" in current_config["fp_solver"]:
                    current_config["fp_solver"]["args"]["max_iter"] = max_iter
                else:
                    current_config["fp_solver"]["args"] = {"max_iter": max_iter}

        # Check if we need to create a new pipeline
        if current_config_name_base != config_name:
            current_config_name_base = config_name

            # Initialize scheduler with the (potentially modified) config
            scheduler = get_scheduler(model=model, **current_config)

            current_pipeline = FlowDiffPipeline(
                model,
                scheduler,
                vae=vae,
                latent_scaling=(
                    config.model.latent_scaling
                    if hasattr(config.model, "latent_scaling")
                    else None
                ),
            ).to(model.device)

        if config_name not in results:
            results[config_name] = {}
        if config_name not in results_images:
            results_images[config_name] = {}
        if config_name not in results_traces:
            results_traces[config_name] = {}

        print(f"Evaluating scheduler: {config_name} with {steps} inference steps")

        (
            fid_score,
            is_score,
            kid_score,
            (precision, recall),
            sample_images,
            num_samples,
        ) = calculate_metrics_with_precomputed(
            precomputed_metrics=precomputed_metrics,
            num_real_samples=num_real_samples,
            pipeline=current_pipeline,
            num_inference_steps=steps,
            device=model.device,
            batch_size=dataloader.batch_size,
            return_samples=True,
        )

        # Store metrics in results dictionary
        metrics = {
            "fid": float(fid_score.item()),
            "is": {
                "mean": float(is_score[0].item()),
                "std": float(is_score[1].item()),
            },
            "kid": {
                "mean": float(kid_score[0].item()),
                "std": float(kid_score[1].item()),
            },
            "precision": float(precision.item()),
            "recall": float(recall.item()),
            "max_iter": max_iter if is_implicit else None,
            "scheduler_name": name,  # Original scheduler name (without max_iter suffix)
            "config_name": config_name,  # Full config name with max_iter
            "num_inference_steps": steps,
            "num_samples": num_samples,
            "scheduler_config": make_yaml_safe(
                current_config
            ),  # Full scheduler configuration (YAML-safe)
        }
        results[config_name][f"{steps}_steps"] = metrics

        # Store sample images (100 images for 5x5 grid)
        sample_images_np = sample_images[:100].detach().cpu().numpy()
        results_images[config_name][f"{steps}_steps"] = sample_images_np

        results_traces[config_name][f"{steps}_steps"] = current_pipeline.logs["trace"]

        print(
            f"Scheduler: {config_name}, Steps: {steps} => FID: {fid_score.item():.4f}, "
            f"IS: {is_score[0].item():.4f} ± {is_score[1].item():.4f}, "
            f"KID: {kid_score[0].item():.6f} ± {kid_score[1].item():.6f}, "
            f"Precision: {precision.item():.4f}, Recall: {recall.item():.4f}, "
            f"Samples: {num_samples}"
        )

        # Save metrics immediately after each evaluation
        filename = f"{config_name}_{steps}_steps.yaml"
        metrics_path = os.path.join(metrics_dir, filename)
        with open(metrics_path, "w") as f:
            yaml.dump(metrics, f, default_flow_style=False, indent=2)
        print(f"Metrics saved to: {metrics_path}")

        # Save images immediately
        npz_path = os.path.join(images_dir, f"{config_name}_{steps}_steps.npz")
        np.savez_compressed(npz_path, images=sample_images_np)
        print(f"Images saved to: {npz_path}")

        # Save consolidated results after each evaluation
        with open(os.path.join(save_dir, "evaluation_metrics.yaml"), "w") as f:
            yaml.dump(results, f, default_flow_style=False, indent=2)

    print(
        f"\nAll metrics saved to: {os.path.join(save_dir, 'evaluation_metrics.yaml')}"
    )

    # Load all images for plotting (including previously computed ones)
    for config_name in results.keys():
        if config_name not in results_images:
            results_images[config_name] = {}
        if config_name not in results_traces:
            results_traces[config_name] = {}
        for step_key in results[config_name].keys():
            if step_key not in results_images[config_name]:
                # Try to load from disk
                steps = step_key.split("_")[0]
                npz_path = os.path.join(images_dir, f"{config_name}_{steps}_steps.npz")
                if os.path.exists(npz_path):
                    try:
                        loaded = np.load(npz_path)
                        results_images[config_name][step_key] = loaded["images"]
                    except Exception as e:
                        print(f"Warning: Could not load images from {npz_path}: {e}")

    plot_evaluation_results(results, save_dir)
    generate_scheduler_image_grids(
        results_images, results, save_dir=save_dir, grid_size=5
    )
    plot_trace_results(results_traces, save_dir)

    return results


def precompute_real_features(
    dataloader,
    device,
    num_batches=None,
):
    """Precompute real image features for FID, KID, and Precision/Recall metrics.

    Args:
        dataloader: DataLoader for the test set
        device: Device to run on
        num_batches: Number of batches to process. If None, uses the entire dataset.

    Returns:
        Tuple of (precomputed_metrics dict, num_samples)
    """
    if num_batches is None:
        print(
            f"Processing entire test set ({len(dataloader)} batches) for real features..."
        )
        num_samples = len(dataloader.dataset)
    else:
        print(f"Processing {num_batches} batches for real features...")
        num_samples = min(num_batches * dataloader.batch_size, len(dataloader.dataset))

    # Initialize metrics
    fid_metric = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    kid_metric = KernelInceptionDistance(
        feature=2048,
        subset_size=min(200, num_samples),
        normalize=False,
    ).to(device)
    pr_metric = PrecisionRecallInception(k=3, device=device)

    real_count = 0
    with torch.no_grad():
        for i, batch in enumerate(
            tqdm(dataloader, desc="Computing real image features", total=num_batches)
        ):
            if num_batches is not None and i >= num_batches:
                break

            batch_images = batch["image"].to(device)

            # Only take as many as needed
            remaining = num_samples - real_count
            if batch_images.shape[0] > remaining:
                batch_images = batch_images[:remaining]

            assert batch_images.min() >= 0.0 and batch_images.max() <= 1.0

            # Convert to uint8 [0, 255]
            original_metrics_batch = (batch_images * 255).clamp(0, 255).byte()

            # Update metrics with real images
            fid_metric.update(original_metrics_batch, real=True)
            kid_metric.update(original_metrics_batch, real=True)
            pr_metric.update(original_metrics_batch, real=True)

            real_count += batch_images.shape[0]

    print(f"Processed {real_count} real images for feature extraction")

    precomputed_metrics = {
        "fid": fid_metric,
        "kid": kid_metric,
        "pr": pr_metric,
    }

    return precomputed_metrics, real_count


def calculate_metrics_with_precomputed(
    precomputed_metrics,
    num_real_samples,
    pipeline,
    num_inference_steps,
    device,
    batch_size,
    return_samples=False,
):
    """Calculate metrics using precomputed real image features.

    Args:
        precomputed_metrics: Dict containing precomputed FID, KID, PR metrics with real features
        num_real_samples: Number of real samples used for precomputation
        pipeline: The generation pipeline
        num_inference_steps: Number of inference steps for generation
        device: Device to run on
        batch_size: Batch size for generation
        return_samples: Whether to return the generated samples
    """
    assert (
        pipeline.vae is not None
    ), "Due to the latest changes only latent is supported for now, revert to previous commit if needed"
    num_samples = num_real_samples

    print(f"Generating {num_samples} samples...")

    # Generate all samples
    generator = torch.Generator(device=device).manual_seed(42)

    generated_latents = pipeline.generate_samples(
        num_samples=num_samples,
        batch_size=batch_size,
        num_inference_steps=num_inference_steps,
        generator=generator,
        return_latents=True,
    )

    # generated_latents is (N, H, W, C) in [0, 1] range
    all_generated = generated_latents.to(device)

    print(f"Generated {all_generated.shape[0]} samples, now computing metrics...")

    # Create deep copies of precomputed metrics (with real features already loaded)
    fid_metric = copy.deepcopy(precomputed_metrics["fid"])
    kid_metric = copy.deepcopy(precomputed_metrics["kid"])
    pr_metric = copy.deepcopy(precomputed_metrics["pr"])

    # IS metric doesn't need real images, create fresh
    is_metric = InceptionScore(normalize=False).to(device)

    # Process generated images in batches
    print("Processing generated images...")
    for i in tqdm(
        range(0, num_samples, batch_size), desc="Processing generated images"
    ):
        end_idx = min(i + batch_size, num_samples)
        gen_batch = pipeline.decode_latents(all_generated[i:end_idx])

        assert gen_batch.min() >= 0.0 and gen_batch.max() <= 1.0

        # Convert to uint8 [0, 255]
        reconstructed_metrics_batch = (gen_batch * 255).clamp(0, 255).byte()

        # Update metrics with generated images only
        fid_metric.update(reconstructed_metrics_batch, real=False)
        is_metric.update(reconstructed_metrics_batch)
        kid_metric.update(reconstructed_metrics_batch, real=False)
        pr_metric.update(reconstructed_metrics_batch, real=False)

    print(f"Total samples processed: {num_samples}")

    # Calculate final scores
    print("Computing FID...")
    fid_score = fid_metric.compute()

    print("Computing IS...")
    is_mean, is_std = is_metric.compute()

    print("Computing KID...")
    kid_mean, kid_std = kid_metric.compute()

    print("Computing Precision and Recall...")
    precision, recall = pr_metric.compute()

    print("\n" + "=" * 50)
    print("EVALUATION METRICS SUMMARY")
    print("=" * 50)
    print(f"FID Score: {fid_score.item():.4f} (lower is better)")
    print(f"IS Score: {is_mean.item():.4f} ± {is_std.item():.4f} (higher is better)")
    print(f"KID Score: {kid_mean.item():.6f} ± {kid_std.item():.6f} (lower is better)")
    print(f"Precision: {precision.item():.4f} (higher is better)")
    print(f"Recall: {recall.item():.4f} (higher is better)")
    print("=" * 50)

    if return_samples:
        # Just return one batch
        sample_images = gen_batch.detach().cpu()
        return (
            fid_score,
            (is_mean, is_std),
            (kid_mean, kid_std),
            (precision, recall),
            sample_images,
            num_samples,
        )

    return (
        fid_score,
        (is_mean, is_std),
        (kid_mean, kid_std),
        (precision, recall),
        num_samples,
    )


def plot_evaluation_results(results, save_dir=None):
    """Plot evaluation metrics for all schedulers and steps."""
    schedulers = list(results.keys())

    # Extract step numbers from the first scheduler
    step_keys = list(results[schedulers[0]].keys())
    steps = [int(key.split("_")[0]) for key in step_keys]

    # Create subplots - expanded to 2x2 for precision/recall
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Scheduler Performance Comparison", fontsize=16, fontweight="bold")

    # Colors for different schedulers
    colors = plt.cm.Set1(np.linspace(0, 1, len(schedulers)))

    # Plot FID scores
    ax1 = axes[0, 0]
    for i, scheduler in enumerate(schedulers):
        fid_scores = [results[scheduler][f"{step}_steps"]["fid"] for step in steps]
        ax1.plot(
            steps,
            fid_scores,
            "o-",
            color=colors[i],
            label=scheduler,
            linewidth=2,
            markersize=6,
        )

    ax1.set_xlabel("Number of Inference Steps")
    ax1.set_ylabel("FID Score")
    ax1.set_title("FID Score (Lower is Better)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot Inception Score means
    ax2 = axes[0, 1]
    for i, scheduler in enumerate(schedulers):
        is_means = [results[scheduler][f"{step}_steps"]["is"]["mean"] for step in steps]
        is_stds = [results[scheduler][f"{step}_steps"]["is"]["std"] for step in steps]
        ax2.errorbar(
            steps,
            is_means,
            yerr=is_stds,
            fmt="o-",
            color=colors[i],
            label=scheduler,
            linewidth=2,
            markersize=6,
            capsize=5,
        )

    ax2.set_xlabel("Number of Inference Steps")
    ax2.set_ylabel("Inception Score")
    ax2.set_title("Inception Score (Higher is Better)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot KID scores
    ax3 = axes[1, 0]
    for i, scheduler in enumerate(schedulers):
        kid_means = [
            results[scheduler][f"{step}_steps"]["kid"]["mean"] for step in steps
        ]
        kid_stds = [results[scheduler][f"{step}_steps"]["kid"]["std"] for step in steps]
        ax3.errorbar(
            steps,
            kid_means,
            yerr=kid_stds,
            fmt="o-",
            color=colors[i],
            label=scheduler,
            linewidth=2,
            markersize=6,
            capsize=5,
        )

    ax3.set_xlabel("Number of Inference Steps")
    ax3.set_ylabel("KID Score")
    ax3.set_title("KID Score (Lower is Better)")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Plot Precision and Recall
    ax4 = axes[1, 1]
    for i, scheduler in enumerate(schedulers):
        precision_scores = [
            results[scheduler][f"{step}_steps"]["precision"] for step in steps
        ]
        recall_scores = [
            results[scheduler][f"{step}_steps"]["recall"] for step in steps
        ]

        # Plot precision
        ax4.plot(
            steps,
            precision_scores,
            "o-",
            color=colors[i],
            label=f"{scheduler} (Precision)",
            linewidth=2,
            markersize=6,
            linestyle="-",
        )

        # Plot recall with dashed line
        ax4.plot(
            steps,
            recall_scores,
            "s--",
            color=colors[i],
            label=f"{scheduler} (Recall)",
            linewidth=2,
            markersize=6,
            linestyle="--",
        )

    ax4.set_xlabel("Number of Inference Steps")
    ax4.set_ylabel("Score")
    ax4.set_title("Precision & Recall (Higher is Better)")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, "evaluation_plots.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plots saved to: {save_path}")

    wandb.log({"eval/metrics": wandb.Image(fig)})
    plt.close(fig)
    return fig


def generate_scheduler_image_grids(results_images, results, save_dir=None, grid_size=5):
    """Generate image grids for each scheduler showing samples at different inference steps."""

    num_grid_images = grid_size * grid_size

    for scheduler_name, step_images in results_images.items():
        print(f"Generating image grid for scheduler: {scheduler_name}")

        # Create a list to hold all step grids
        step_grids = []
        step_labels = []

        for step_key, images in step_images.items():
            steps = step_key.split("_")[0]

            # Get metrics for this step
            metrics = results[scheduler_name][step_key]
            fid = metrics["fid"]
            is_mean = metrics["is"]["mean"]
            kid_mean = metrics["kid"]["mean"]

            # Format label with metrics
            label = f"{steps} steps\nFID: {fid:.2f} | IS: {is_mean:.2f} | KID: {kid_mean:.4f}"
            step_labels.append(label)

            # Create grid for this step (take first num_grid_images images)
            grid_images = (
                images[:num_grid_images] if len(images) > num_grid_images else images
            )
            grid = make_grid(
                grid_images.transpose(0, 2, 3, 1), rows=grid_size, cols=grid_size
            )
            step_grids.append(grid)

        # Create combined figure
        fig, axes = plt.subplots(1, len(step_grids), figsize=(4 * len(step_grids), 6))
        if len(step_grids) == 1:
            axes = [axes]

        fig.suptitle(
            f"{scheduler_name}",
            fontsize=16,
            y=0.95,
        )

        for i, (grid, label) in enumerate(zip(step_grids, step_labels)):
            axes[i].imshow(grid)
            axes[i].set_title(
                label, fontsize=12
            )  # Reduced font size for multi-line title
            axes[i].axis("off")

        plt.subplots_adjust(
            wspace=0.3, top=0.9
        )  # Add horizontal spacing and top margin

        plt.tight_layout()

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"{scheduler_name}_inference_steps.png")
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Image grid saved to: {save_path}")

        # Log to wandb
        wandb.log({f"eval/{scheduler_name}": wandb.Image(fig)})
        plt.close(fig)


def plot_trace_results(results_traces, save_dir=None):
    """Generate plots from the trace results for each scheduler and step configuration."""

    if not results_traces:
        print("No trace results to plot")
        return

    # Get all schedulers and steps
    schedulers = list(results_traces.keys())

    for scheduler_name, step_traces in results_traces.items():
        print(f"Generating trace plots for scheduler: {scheduler_name}")

        # Get number of different step configurations
        step_keys = list(step_traces.keys())
        num_steps = len(step_keys)

        if num_steps == 0:
            continue

        # Create subplots grid for this scheduler
        cols = min(5, num_steps)  # Max 5 columns
        rows = (num_steps + cols - 1) // cols  # Ceiling division

        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4 * rows))

        # Handle single subplot case
        if num_steps == 1:
            axes = [axes]
        elif rows == 1:
            axes = [axes] if cols == 1 else axes
        else:
            axes = axes.flatten()

        fig.suptitle(
            f"Fixed Point Convergence Traces - {scheduler_name}",
            fontsize=16,
            fontweight="bold",
        )

        # Store all trace data for this scheduler
        all_trace_data = {}

        # Find the maximum number of diffusion steps across all step configurations for consistent colorbar
        max_diffusion_steps = 0
        for step_key, trace_data in step_traces.items():
            if trace_data is not None and len(trace_data) > 0:
                max_diffusion_steps = max(max_diffusion_steps, len(trace_data))

        # Create shared colormap normalization
        if max_diffusion_steps > 1:
            norm = plt.Normalize(vmin=0, vmax=max_diffusion_steps - 1)
            colormap = plt.cm.viridis

        for i, (step_key, trace_data) in enumerate(step_traces.items()):
            steps = step_key.split("_")[0]
            ax = axes[i]

            if trace_data is not None and len(trace_data) > 0:
                # Plot the trace data - list of lists where each inner list is a trace for a diffusion step
                if isinstance(trace_data, list) and len(trace_data) > 0:
                    # Plot all traces using shared colormap
                    for j, trace_values in enumerate(trace_data):
                        if (
                            isinstance(trace_values, (list, np.ndarray))
                            and len(trace_values) > 0
                        ):
                            color = (
                                colormap(norm(j)) if max_diffusion_steps > 1 else "blue"
                            )
                            ax.plot(
                                trace_values,
                                color=color,
                                linewidth=1.5,
                                alpha=0.8,
                            )

                    ax.set_ylabel("Trace Value (log scale)")
                    ax.set_yscale("log")
                    ax.set_xlabel("Iteration")
                    ax.set_title(f"{steps} Inference Steps")
                    ax.grid(True, alpha=0.3)
                    ax.set_xlim(left=0)

                    # Store trace data for saving
                    all_trace_data[step_key] = trace_data
            else:
                # No data to plot
                ax.text(
                    0.5,
                    0.5,
                    f"No trace data\n{steps} steps",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=12,
                )
                ax.set_title(f"{steps} Inference Steps")

        # Add shared colorbar after all subplots are created
        if max_diffusion_steps > 1:
            sm = plt.cm.ScalarMappable(cmap=colormap, norm=norm)
            sm.set_array([])
            # Position colorbar to the right of all subplots
            cbar = fig.colorbar(sm, ax=axes, shrink=0.8, aspect=30, pad=0.05)
            cbar.set_label("Diffusion Step", rotation=270, labelpad=20)
            cbar.set_ticks(
                np.linspace(0, max_diffusion_steps - 1, min(6, max_diffusion_steps))
            )
            cbar.set_ticklabels(
                [
                    f"{int(i)+1}"
                    for i in np.linspace(
                        0, max_diffusion_steps - 1, min(6, max_diffusion_steps)
                    )
                ]
            )

        # Hide unused subplots
        for i in range(num_steps, len(axes)):
            axes[i].axis("off")

        plt.tight_layout()

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

            # Save plot
            plot_save_path = os.path.join(save_dir, f"{scheduler_name}_all_traces.png")
            plt.savefig(plot_save_path, dpi=300, bbox_inches="tight")
            print(f"Trace plot saved to: {plot_save_path}")

            # Save all trace data for this scheduler
            if all_trace_data:
                data_save_path = os.path.join(
                    save_dir, f"{scheduler_name}_all_traces_data.npz"
                )

                # Flatten all trace data with descriptive keys
                all_arrays = {}
                for step_key, trace_data in all_trace_data.items():
                    steps = step_key.split("_")[0]
                    for j, trace_values in enumerate(trace_data):
                        if (
                            isinstance(trace_values, (list, np.ndarray))
                            and len(trace_values) > 0
                        ):
                            key = f"{steps}steps_diffusion_step_{j+1}"
                            all_arrays[key] = np.array(trace_values)

                if all_arrays:
                    np.savez_compressed(data_save_path, **all_arrays)
                    print(f"All trace data saved to: {data_save_path}")

        # Log to wandb
        wandb.log({f"eval/traces_{scheduler_name}": wandb.Image(fig)})
        plt.close(fig)
