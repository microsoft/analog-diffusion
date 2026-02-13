"""
Evaluation Script for Latent Flow Matching Models
==================================================
Evaluates different sampling schemes with various configurations
and computes FID, KID, and Inception Score metrics.
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

# Fix scipy/BLAS threading issues that cause hangs on clusters
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from torchvision.utils import save_image

# Metrics
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance
from torchmetrics.image.inception import InceptionScore

# Local imports
from utils.flow_matching import LatentFlowMatching
from utils.models import load_model_from_checkpoint
from utils.plots import analyze_lipschitz, compare_samplers_from_eval, plot_fid_vs_steps

# =============================================================================
# Available Samplers
# =============================================================================

# Sampler configurations: each entry defines the method name and default kwargs
# Format: "sampler_name": {"method": "method_name", **default_kwargs}
SAMPLER_CONFIGS = {
    # Explicit samplers (no fixed-point iteration)
    "euler": {
        "method": "sample",
    },
    "midpoint": {
        "method": "sample_midpoint",
    },
    "heun": {
        "method": "sample_heun",
    },
    # Implicit samplers with fixed-point iteration
    "implicit_euler": {
        "method": "sample_implicit_euler",
        "solver": "fixed_point_iter",
        "warm_start": True,
        "tol": 5e-4,
    },
    "implicit_euler_cold": {
        "method": "sample_implicit_euler",
        "solver": "fixed_point_iter",
        "warm_start": False,
        "tol": 5e-4,
    },
    "implicit_broyden": {
        "method": "sample_implicit_euler",
        "solver": "broyden",
        "tol": 5e-4,
        "warm_start": True,
    },
    "implicit_broyden_cold": {
        "method": "sample_implicit_euler",
        "solver": "broyden",
        "tol": 5e-4,
        "warm_start": False,
    },
    "crank_nicolson": {
        "method": "sample_crank_nicolson",
        "solver": "fixed_point_iter",
        "tol": 5e-4,
    },
    "crank_nicolson_broyden": {
        "method": "sample_crank_nicolson",
        "solver": "broyden",
        "tol": 5e-4,
    },
}

EXPLICIT_SAMPLERS = ["euler", "midpoint", "heun"]
IMPLICIT_SAMPLERS = [
    name for name in SAMPLER_CONFIGS.keys() if name not in EXPLICIT_SAMPLERS
]
ALL_SAMPLERS = list(SAMPLER_CONFIGS.keys())


def get_sampler_method(flow_matching: LatentFlowMatching, sampler: str):
    """
    Get the sampling method and default kwargs from LatentFlowMatching based on sampler name.

    Returns:
        tuple: (method, default_kwargs) where method is the callable and default_kwargs
               are the sampler-specific defaults that can be overridden.
    """
    if sampler not in SAMPLER_CONFIGS:
        raise ValueError(
            f"Unknown sampler: {sampler}. Available: {list(SAMPLER_CONFIGS.keys())}"
        )

    config = SAMPLER_CONFIGS[sampler].copy()
    method_name = config.pop("method")
    method = getattr(flow_matching, method_name)

    # Return method and the remaining config as default kwargs
    return method, config


# =============================================================================
# Metrics Computation
# =============================================================================


class MetricsComputer:
    """Computes FID, KID, and IS metrics for generated images."""

    def __init__(
        self,
        device: torch.device,
        real_images_path: Optional[str] = None,
        max_images: int = 50000,
    ):
        """
        Args:
            device: Device to run metrics on
            real_images_path: Path to real images for FID/KID computation
            max_images: Maximum number of real images to use for metrics computation
        """
        self.device = device
        self.max_images = max_images

        # Initialize metrics - they share features via feature_network parameter
        # We'll extract features once and update the internal states directly
        self.fid = FrechetInceptionDistance(
            normalize=True, reset_real_features=False
        ).to(device)
        self.kid = KernelInceptionDistance(
            subset_size=min(100, max_images), normalize=True, reset_real_features=False
        ).to(device)
        self.inception_score = InceptionScore(normalize=True).to(device)

        self.real_images_loaded = False
        if real_images_path:
            self.load_real_images(real_images_path)

    def load_real_images(self, path: str):
        """Load real images for FID/KID computation."""
        from torchvision import transforms
        from torchvision.datasets import ImageFolder
        from torch.utils.data import DataLoader

        print(f"Loading real images from {path}...")

        transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(256),
                transforms.ToTensor(),
            ]
        )

        dataset = ImageFolder(path, transform=transform)
        num_images = min(len(dataset), self.max_images)

        dataloader = DataLoader(
            dataset,
            batch_size=256,
            shuffle=False,
            num_workers=8,  # Avoid multiprocessing issues on clusters
            pin_memory=True,
        )

        count = 0
        with torch.no_grad():
            for images, _ in tqdm(dataloader, desc="Loading real images"):
                if count >= num_images:
                    break
                images = images.to(self.device)
                # Images are already in [0, 1] from ToTensor()
                self.fid.update(images, real=True)
                self.kid.update(images, real=True)
                count += images.shape[0]

        self.real_images_loaded = True
        self.num_real_images = count
        print(f"Loaded {count} real images for metrics computation")

    def reset_to_real_only(self):
        """Reset only the fake/generated features, keeping real features intact."""
        self.fid.reset()
        self.kid.reset()
        self.inception_score.reset()

    @torch.no_grad()
    def update_with_generated(self, images: torch.Tensor):
        """
        Update metrics with generated images.

        Args:
            images: Generated images in [0, 1] range, shape (B, 3, H, W)
        """
        self.fid.update(images, real=False)
        self.kid.update(images, real=False)
        self.inception_score.update(images)

    def compute(self) -> dict:
        """Compute all metrics and return as dictionary."""
        import time

        results = {}

        # Force GPU sync before compute to flush any pending operations
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            print(
                f"  GPU memory before compute: {allocated:.1f}GB allocated, {reserved:.1f}GB reserved",
                flush=True,
            )

        # FID - move features to CPU to avoid GPU memory issues during matrix operations
        try:
            print("  Computing FID...", end=" ", flush=True)
            t0 = time.time()
            # Move to CPU for compute to avoid GPU memory issues with large covariance matrices
            orig_device = self.fid.real_features_sum.device
            self.fid.cpu()
            fid_value = self.fid.compute().item()
            self.fid.to(orig_device)
            results["fid"] = fid_value
            print(f"done [{time.time() - t0:.1f}s]", flush=True)
        except Exception as e:
            print(f"failed: {e}", flush=True)
            import traceback

            traceback.print_exc()
            results["fid"] = None

        # KID - move to CPU for kernel computation
        try:
            print("  Computing KID...", end=" ", flush=True)
            t0 = time.time()
            orig_device = (
                self.kid.real_features[0].device
                if self.kid.real_features
                else self.device
            )
            self.kid.cpu()
            kid_mean, kid_std = self.kid.compute()
            self.kid.to(orig_device)
            results["kid_mean"] = kid_mean.item()
            results["kid_std"] = kid_std.item()
            print(f"done [{time.time() - t0:.1f}s]", flush=True)
        except Exception as e:
            print(f"failed: {e}", flush=True)
            import traceback

            traceback.print_exc()
            results["kid_mean"] = None
            results["kid_std"] = None

        # Inception Score
        try:
            print("  Computing IS...", end=" ", flush=True)
            t0 = time.time()
            is_mean, is_std = self.inception_score.compute()
            results["is_mean"] = is_mean.item()
            results["is_std"] = is_std.item()
            print(f"done [{time.time() - t0:.1f}s]", flush=True)
        except Exception as e:
            print(f"failed: {e}", flush=True)
            import traceback

            traceback.print_exc()
            results["is_mean"] = None
            results["is_std"] = None

        return results

    def reset(self):
        """Reset all metrics for next evaluation."""
        self.fid.reset()
        self.kid.reset()
        self.inception_score.reset()


# =============================================================================
# Results Management
# =============================================================================


def load_results(results_path: str) -> dict:
    """Load existing results from JSON file. For concurrent use, prefer atomic_update_results."""

    if os.path.exists(results_path):
        with open(results_path, "r") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError as e:
                print(f"Warning: Failed to parse {results_path}: {e}")
                print("Starting with empty results.")
                return {"experiments": [], "metadata": {}}
    return {"experiments": [], "metadata": {}}


def save_results(results: dict, results_path: str):
    """Save results to JSON file. For concurrent use, prefer atomic_update_results."""
    os.makedirs(os.path.dirname(results_path), exist_ok=True)

    data = json.dumps(results, indent=2)
    with open(results_path, "w") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())

    # Verify the write by reading back and comparing length.
    # Blobfuse's write-back cache can silently truncate uploads to blob storage,
    # so we retry if the read-back doesn't match.
    for attempt in range(3):
        try:
            with open(results_path, "r") as f:
                readback = f.read()
            if len(readback) == len(data):
                break
            print(
                f"Warning: results.json write verification failed "
                f"(wrote {len(data)} bytes, read back {len(readback)} bytes). "
                f"Retrying ({attempt + 1}/3)..."
            )
            with open(results_path, "w") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        except Exception as e:
            print(f"Warning: results.json read-back failed: {e}")


def atomic_update_results(results_path: str, update_fn):
    """
    Atomically read-modify-write results.json under an exclusive lock.

    Holds an exclusive lock file for the entire load → update_fn → save cycle,
    preventing concurrent processes from clobbering each other's writes.

    Args:
        results_path: Path to results.json
        update_fn: Callable(results_dict) -> None. Mutates the dict in-place.
    """
    import fcntl

    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    lock_path = results_path + ".lock"

    with open(lock_path, "w") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            # Read current state
            results = load_results(results_path)

            # Apply caller's mutation
            update_fn(results)

            # Write directly (no temp+rename; os.replace is not atomic on blobfuse)
            save_results(results, results_path)
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def result_exists(results: dict, config: dict, num_samples: int) -> tuple[bool, bool]:
    """
    Check if a result with the same config already exists.

    Returns:
        (exists, should_skip): exists indicates if config was found,
                               should_skip indicates if we should skip (True if existing has >= samples)
    """
    for i, exp in enumerate(results["experiments"]):
        if all(exp["config"].get(k) == v for k, v in config.items()):
            existing_samples = exp.get("metrics", {}).get("num_samples", 0)
            if existing_samples >= num_samples:
                return True, True  # Exists with same or more samples, skip
            else:
                # Exists with fewer samples, remove old result so we can add new one
                results["experiments"].pop(i)
                return True, False  # Exists but should re-run with more samples
    return False, False


def metric_file_exists(
    checkpoint_experiment_dir: str,
    sampler: str,
    num_steps: int,
    max_iters: Optional[int],
    num_samples: int,
) -> tuple[bool, bool]:
    """
    Check if an individual metric JSON file already exists on disk.
    This is a fallback for when results.json is corrupted or incomplete but
    the individual metric file was successfully written.

    Returns:
        (exists, should_skip): same semantics as result_exists.
    """
    metric_name = f"{sampler}_steps{num_steps}"
    if max_iters is not None:
        metric_name += f"_iters{max_iters}"
    metric_path = os.path.join(
        checkpoint_experiment_dir, "metrics", f"{metric_name}.json"
    )
    if not os.path.exists(metric_path):
        return False, False

    try:
        with open(metric_path, "r") as f:
            data = json.load(f)
        existing_samples = data.get("metrics", {}).get("num_samples", 0)
        if existing_samples >= num_samples:
            return True, True
        else:
            return True, False
    except (json.JSONDecodeError, OSError):
        return False, False


def reconstruct_results_from_metrics(checkpoint_experiment_dir: str) -> dict:
    """
    Reconstruct a results dict from individual metric JSON files in the metrics/ dir.

    Use this to recover from corrupted results.json files.

    Args:
        checkpoint_experiment_dir: Path containing the metrics/ subdirectory

    Returns:
        dict with "experiments" list rebuilt from individual files
    """
    metrics_dir = os.path.join(checkpoint_experiment_dir, "metrics")
    results = {"experiments": [], "metadata": {}}

    if not os.path.isdir(metrics_dir):
        return results

    for fname in sorted(os.listdir(metrics_dir)):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(metrics_dir, fname)
        try:
            with open(fpath, "r") as f:
                experiment_result = json.load(f)
            results["experiments"].append(experiment_result)
        except (json.JSONDecodeError, OSError) as e:
            print(f"Warning: Could not read {fpath}: {e}")

    return results


# =============================================================================
# Evaluation Functions
# =============================================================================


def evaluate_single_config(
    flow_matching: LatentFlowMatching,
    metrics_computer: MetricsComputer,
    sampler: str,
    num_steps: int,
    num_samples: int,
    latent_shape: tuple,
    device: torch.device,
    batch_size: int = 16,
    max_iters: int = 5,
    save_samples_path: Optional[str] = None,
    save_samples_npz_path: Optional[str] = None,
    num_samples_to_save: int = 64,
) -> dict:
    """
    Evaluate a single configuration and return metrics.
    Generates samples in batches and updates metrics incrementally to save memory.
    """
    import time

    sampler_method, sampler_defaults = get_sampler_method(flow_matching, sampler)
    num_batches = (num_samples + batch_size - 1) // batch_size

    # For saving samples (only keep first num_samples_to_save)
    samples_to_save = []
    samples_saved = 0

    # Timing accumulators
    total_sample_time = 0.0
    total_metric_time = 0.0

    with torch.no_grad():
        for i in tqdm(
            range(num_batches), desc=f"Generating ({sampler}, steps={num_steps})"
        ):
            current_batch_size = min(batch_size, num_samples - i * batch_size)

            # Build kwargs: start with sampler defaults, then add common args
            kwargs = {
                **sampler_defaults,  # Sampler-specific defaults (solver, tol, warm_start, etc.)
                "batch_size": current_batch_size,
                "latent_shape": latent_shape,
                "num_steps": num_steps,
                "device": device,
                "return_latents": False,
            }

            # Override max_iters if this is an implicit sampler
            if sampler in IMPLICIT_SAMPLERS:
                kwargs["max_iters"] = max_iters

            t0 = time.time()
            samples = sampler_method(**kwargs)
            torch.cuda.synchronize()
            total_sample_time += time.time() - t0

            # Normalize to [0, 1]
            samples = samples.clamp(-1, 1)
            samples = (samples + 1) / 2

            # Update metrics immediately
            t0 = time.time()
            metrics_computer.update_with_generated(samples)
            torch.cuda.synchronize()
            total_metric_time += time.time() - t0

            # Save samples for visualization (only first num_samples_to_save)
            if samples_saved < num_samples_to_save:
                num_to_keep = min(len(samples), num_samples_to_save - samples_saved)
                samples_to_save.append(samples[:num_to_keep].cpu())
                samples_saved += num_to_keep

    print(
        f"  Sampling time: {total_sample_time:.1f}s, Metric update time: {total_metric_time:.1f}s",
        flush=True,
    )

    # Concatenate saved samples
    if samples_to_save:
        saved_samples = torch.cat(samples_to_save, dim=0)

        # Save sample grid if requested
        if save_samples_path:
            t0 = time.time()
            os.makedirs(os.path.dirname(save_samples_path), exist_ok=True)
            nrow = int(min(len(saved_samples), 64) ** 0.5)
            save_image(saved_samples[:64], save_samples_path, nrow=nrow)
            print(f"  Grid save time: {time.time() - t0:.1f}s", flush=True)

        # Save samples as half precision torch tensor for later visualization
        if save_samples_npz_path:
            t0 = time.time()
            os.makedirs(os.path.dirname(save_samples_npz_path), exist_ok=True)
            torch.save(saved_samples.half(), save_samples_npz_path)
            print(f"  Samples save time: {time.time() - t0:.1f}s", flush=True)

    # Compute metrics
    t0 = time.time()
    metrics = metrics_computer.compute()
    print(f"  Metrics compute time: {time.time() - t0:.1f}s", flush=True)

    # Add sample info
    metrics["num_samples"] = num_samples
    return metrics


def run_evaluation(
    checkpoint_path: str,
    experiment_dir: str,
    real_images_path: str,
    samplers: list[str],
    num_steps_list: list[int],
    max_iters_list: list[int],
    num_samples: Optional[int] = None,
    batch_size: int = 16,
    architecture: str = "unet",
    image_size: int = 256,
    device: torch.device = torch.device("cuda"),
    save_sample_grids: bool = True,
    skip_existing: bool = True,
    lipschitz_batches: int = 0,
    plot_dir: Optional[str] = None,
):
    """
    Run full evaluation across all configurations.
    """
    # Create checkpoint-specific subdirectory
    checkpoint_name = Path(
        checkpoint_path
    ).stem  # e.g., "checkpoint_050000" or "final_model_ema"
    checkpoint_experiment_dir = os.path.join(experiment_dir, checkpoint_name)
    os.makedirs(checkpoint_experiment_dir, exist_ok=True)
    results_path = os.path.join(checkpoint_experiment_dir, "results.json")

    # Load existing results (for skip_existing checks within this process)
    results = load_results(results_path)

    # Update metadata atomically
    metadata = {
        "checkpoint_path": os.path.realpath(checkpoint_path),
        "checkpoint_name": checkpoint_name,
        "real_images_path": os.path.realpath(real_images_path),
        "architecture": architecture,
        "image_size": image_size,
        "num_samples": num_samples,
        "samplers": samplers,
        "last_updated": datetime.now().isoformat(),
    }
    atomic_update_results(results_path, lambda r: r.update({"metadata": metadata}))

    # Load model
    print("=" * 60)
    print("Loading model...")
    print("=" * 60)

    latent_size = image_size // 8
    latent_channels = 4
    latent_shape = (latent_channels, latent_size, latent_size)

    model, vae = load_model_from_checkpoint(
        checkpoint_path=checkpoint_path,
        architecture=architecture,
        latent_size=latent_size,
        latent_channels=latent_channels,
        device=device,
        use_ema=True,
    )

    flow_matching = LatentFlowMatching(model, vae)

    # Initialize metrics computer
    print("\n" + "=" * 60)
    print("Initializing metrics...")
    print("=" * 60)
    metrics_computer = MetricsComputer(
        device, real_images_path, max_images=num_samples or 50000
    )

    # Set num_samples to real dataset size if not specified
    if num_samples is None:
        num_samples = metrics_computer.num_real_images
        print(f"Using num_samples={num_samples} (matching real dataset size)")

    # Run evaluations
    print("\n" + "=" * 60)
    print("Running evaluations...")
    print("=" * 60)

    total_configs = 0
    for sampler in samplers:
        for num_steps in num_steps_list:
            if sampler in IMPLICIT_SAMPLERS:
                for max_iters in max_iters_list:
                    total_configs += 1
            else:
                total_configs += 1

    config_idx = 0
    for sampler in samplers:
        for num_steps in num_steps_list:
            # Determine max_iters values to iterate over
            if sampler in IMPLICIT_SAMPLERS:
                iters_to_run = max_iters_list
            else:
                iters_to_run = [None]  # Explicit samplers don't use max_iters

            for max_iters in iters_to_run:
                config_idx += 1

                # Build config dict
                config = {
                    "checkpoint": checkpoint_name,
                    "sampler": sampler,
                    "num_steps": num_steps,
                }
                if max_iters is not None:
                    config["max_iters"] = max_iters

                # Check if result already exists (in-memory results.json)
                exists, should_skip = result_exists(results, config, num_samples)

                # Fallback: also check the individual metric file on disk
                # (handles corrupted/incomplete results.json)
                if not should_skip:
                    file_exists, file_skip = metric_file_exists(
                        checkpoint_experiment_dir,
                        sampler,
                        num_steps,
                        max_iters,
                        num_samples,
                    )
                    if file_skip:
                        exists, should_skip = file_exists, file_skip

                if skip_existing and should_skip:
                    print(
                        f"\n[{config_idx}/{total_configs}] Skipping existing: {config}"
                    )
                    continue

                if exists and not should_skip:
                    print(
                        f"\n[{config_idx}/{total_configs}] Re-running with more samples: {config}"
                    )
                else:
                    print(f"\n[{config_idx}/{total_configs}] Evaluating: {config}")

                # Reset metrics to real-only state (no need to reload real images)
                metrics_computer.reset_to_real_only()

                # Sample grid path
                sample_grid_path = None
                if save_sample_grids:
                    grid_name = f"{sampler}_steps{num_steps}"
                    if max_iters is not None:
                        grid_name += f"_iters{max_iters}"
                    grid_name += ".png"
                    sample_grid_path = os.path.join(
                        checkpoint_experiment_dir, "samples", grid_name
                    )

                # Samples path (always save for later visualization)
                samples_name = f"{sampler}_steps{num_steps}"
                if max_iters is not None:
                    samples_name += f"_iters{max_iters}"
                samples_name += ".pt"
                samples_npz_path = os.path.join(
                    checkpoint_experiment_dir, "samples_pt", samples_name
                )

                # Run evaluation
                try:
                    metrics = evaluate_single_config(
                        flow_matching=flow_matching,
                        metrics_computer=metrics_computer,
                        sampler=sampler,
                        num_steps=num_steps,
                        num_samples=num_samples,
                        latent_shape=latent_shape,
                        device=device,
                        batch_size=batch_size,
                        max_iters=max_iters if max_iters is not None else 5,
                        save_samples_path=sample_grid_path,
                        save_samples_npz_path=samples_npz_path,
                        num_samples_to_save=100,
                    )

                    # Store result atomically (re-reads file to avoid clobbering concurrent writes)
                    experiment_result = {
                        "config": config,
                        "metrics": metrics,
                        "timestamp": datetime.now().isoformat(),
                    }
                    results["experiments"].append(experiment_result)

                    import time

                    t0 = time.time()
                    atomic_update_results(
                        results_path,
                        lambda r, er=experiment_result: r["experiments"].append(er),
                    )
                    print(f"  Results save time: {time.time() - t0:.1f}s", flush=True)

                    # Save individual metric file (immune to blobfuse corruption)
                    metrics_dir = os.path.join(checkpoint_experiment_dir, "metrics")
                    os.makedirs(metrics_dir, exist_ok=True)
                    metric_name = f"{sampler}_steps{num_steps}"
                    if max_iters is not None:
                        metric_name += f"_iters{max_iters}"
                    metric_path = os.path.join(metrics_dir, f"{metric_name}.json")
                    with open(metric_path, "w") as mf:
                        mf.write(json.dumps(experiment_result, indent=2))
                        mf.flush()
                        os.fsync(mf.fileno())

                    # Print results
                    print(
                        f"  FID: {metrics.get('fid', 'N/A'):.2f}"
                        if metrics.get("fid")
                        else "  FID: N/A"
                    )
                    print(
                        f"  KID: {metrics.get('kid_mean', 'N/A'):.4f} ± {metrics.get('kid_std', 'N/A'):.4f}"
                        if metrics.get("kid_mean")
                        else "  KID: N/A"
                    )
                    print(
                        f"  IS: {metrics.get('is_mean', 'N/A'):.2f} ± {metrics.get('is_std', 'N/A'):.2f}"
                        if metrics.get("is_mean")
                        else "  IS: N/A"
                    )

                except Exception as e:
                    print(f"  ERROR: {e}")
                    import traceback

                    traceback.print_exc()

                    # Store error result atomically
                    experiment_result = {
                        "config": config,
                        "error": str(e),
                        "timestamp": datetime.now().isoformat(),
                    }
                    results["experiments"].append(experiment_result)
                    atomic_update_results(
                        results_path,
                        lambda r, er=experiment_result: r["experiments"].append(er),
                    )

                    # Save individual error file
                    metrics_dir = os.path.join(checkpoint_experiment_dir, "metrics")
                    os.makedirs(metrics_dir, exist_ok=True)
                    metric_name = f"{sampler}_steps{num_steps}"
                    if max_iters is not None:
                        metric_name += f"_iters{max_iters}"
                    metric_path = os.path.join(metrics_dir, f"{metric_name}.json")
                    with open(metric_path, "w") as mf:
                        mf.write(json.dumps(experiment_result, indent=2))
                        mf.flush()
                        os.fsync(mf.fileno())

    # Final save: write the complete in-memory results as a safety net,
    # in case any incremental writes were lost on blobfuse.
    save_results(results, results_path)

    print("\n" + "=" * 60)
    print(f"Evaluation complete! Results saved to: {results_path}")
    print("=" * 60)

    # Create plots directory
    plots_dir = os.path.join(checkpoint_experiment_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Run Lipschitz analysis if requested
    if lipschitz_batches > 0:
        print("\n" + "=" * 60)
        print("Running Lipschitz analysis...")
        print("=" * 60)

        # Create a simple dataloader from real images for Lipschitz analysis
        from torchvision import transforms
        from torchvision.datasets import ImageFolder
        from torch.utils.data import DataLoader

        transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )
        dataset = ImageFolder(real_images_path, transform=transform)
        lipschitz_dataloader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=0
        )

        analyze_lipschitz(
            model=model,
            dataloader=lipschitz_dataloader,
            device=device,
            save_dir=plots_dir,
            vae=vae,
            num_batches=lipschitz_batches,
            checkpoint_name=checkpoint_name,
            skip_existing=skip_existing,
        )

    # Generate sampler comparison visualization
    print("\n" + "=" * 60)
    print("Generating sampler comparison plot...")
    print("=" * 60)

    try:
        compare_samplers_from_eval(
            experiment_dir=experiment_dir,
            checkpoint_name=checkpoint_name,
            num_steps_list=num_steps_list,
            explicit_sampler="euler" if "euler" in samplers else samplers[0],
            implicit_sampler="implicit_broyden",
            max_iters_list=max_iters_list,
            num_samples=16,
            save_dir=plots_dir,
        )

        # Save additional copy to plot_dir if specified
        if plot_dir is not None:
            samples_plot_dir = os.path.join(plot_dir, "samples_over_steps")
            os.makedirs(samples_plot_dir, exist_ok=True)
            # Build config name from checkpoint path (grandparent/parent if nested)
            checkpoint_parent = Path(checkpoint_path).parent.name
            checkpoint_grandparent = Path(checkpoint_path).parent.parent.name
            # Only include grandparent if it's not a generic name like "models"
            if checkpoint_grandparent.lower() in ("models", "checkpoints", "blob"):
                config_name = checkpoint_parent
            else:
                config_name = f"{checkpoint_grandparent}-{checkpoint_parent}"
            # Sanitize filename: replace / with - to avoid directory issues
            safe_name = config_name.replace("/", "-").replace("\\", "-")
            plot_copy_path = os.path.join(
                samples_plot_dir, f"{safe_name}_{checkpoint_name}.png"
            )
            import shutil

            src_plot = os.path.join(plots_dir, "sampler_comparison.png")
            if os.path.exists(src_plot):
                shutil.copy(src_plot, plot_copy_path)
                print(f"Plot copied to: {plot_copy_path}")
    except Exception as e:
        print(f"Warning: Could not generate sampler comparison: {e}")

    # Generate FID vs steps plot
    print("\n" + "=" * 60)
    print("Generating FID vs steps plot...")
    print("=" * 60)

    try:
        title_suffix = f" ({checkpoint_name})"
        fid_plot_path = os.path.join(plots_dir, "fid_vs_steps.png")
        fig = plot_fid_vs_steps(
            experiment_dir=experiment_dir,
            checkpoint_name=checkpoint_name,
            save_path=fid_plot_path,
            title_suffix=title_suffix,
        )
        plt.close(fig)

        # Save additional copy to plot_dir if specified
        if plot_dir is not None:
            fid_plot_dir = os.path.join(plot_dir, "fid_over_steps")
            os.makedirs(fid_plot_dir, exist_ok=True)
            fid_plot_copy_path = os.path.join(
                fid_plot_dir, f"{safe_name}_{checkpoint_name}.png"
            )
            import shutil

            if os.path.exists(fid_plot_path):
                shutil.copy(fid_plot_path, fid_plot_copy_path)
                print(f"FID plot copied to: {fid_plot_copy_path}")
    except Exception as e:
        print(f"Warning: Could not generate FID vs steps plot: {e}")

    return results


# =============================================================================
# Config Loading
# =============================================================================


def load_model_config(checkpoint_path: str) -> Optional[dict]:
    """
    Load model config from the checkpoint directory.
    Looks for model_config.json in the same directory as the checkpoint.
    """
    checkpoint_dir = os.path.dirname(checkpoint_path)
    config_path = os.path.join(checkpoint_dir, "model_config.json")

    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = json.load(f)
        print(f"Loaded model config from: {config_path}")
        return config

    # Also try parent directory (in case checkpoint is in a subdirectory)
    parent_config = os.path.join(os.path.dirname(checkpoint_dir), "model_config.json")
    if os.path.exists(parent_config):
        with open(parent_config, "r") as f:
            config = json.load(f)
        print(f"Loaded model config from: {parent_config}")
        return config

    return None


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate flow matching sampling schemes",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required arguments
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--real_images",
        type=str,
        default=None,
        help="Path to real images for FID/KID computation (ImageFolder format). If not provided, tries to use data_root from model config.",
    )
    parser.add_argument(
        "--experiment_dir",
        type=str,
        default=None,
        help="Directory to save results (defaults to checkpoint_dir/eval or checkpoint_dir/eval_debug in --debug mode)",
    )

    # Evaluation configurations
    parser.add_argument(
        "--samplers",
        type=str,
        nargs="+",
        default=[
            "euler",
            "midpoint",
            "heun",
            "implicit_broyden",
            "implicit_euler",
            "crank_nicolson_broyden",
        ],  # ALL_SAMPLERS,
        choices=ALL_SAMPLERS,
        help="Samplers to evaluate",
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        nargs="+",
        default=[2, 4, 8, 16, 32, 64, 128],
        help="Number of integration steps to evaluate",
    )
    parser.add_argument(
        "--max_iters",
        type=int,
        nargs="+",
        default=[5, 100],  #  [5, 10, 50, 100],
        help="Max iterations for implicit solvers",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Number of samples to generate for each config (defaults to real dataset size)",
    )

    # Model configuration (can be overridden, but will use config file if available)
    parser.add_argument(
        "--architecture",
        type=str,
        default=None,
        help="Model architecture: 'unet' or DiT format like 'dit-s/2' (auto-detected from model_config.json if not provided)",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=None,
        help="Image size (auto-detected from model_config.json if not provided)",
    )

    # Other options
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="Batch size for generation",
    )
    parser.add_argument(
        "--no_sample_grids",
        action="store_true",
        help="Don't save sample grids",
    )
    parser.add_argument(
        "--no_skip_existing",
        action="store_true",
        help="Re-run even if result already exists",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run on",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode: quick smoketest with minimal samples and configs",
    )
    parser.add_argument(
        "--lipschitz_batches",
        type=int,
        default=0,
        help="Number of batches for Lipschitz analysis (0 to skip)",
    )
    parser.add_argument(
        "--plot_dir",
        type=str,
        default=None,
        help="Directory to save a copy of the sampler comparison plot (uses config name as filename)",
    )

    args = parser.parse_args()

    # Set default experiment_dir based on checkpoint location
    checkpoint_dir = os.path.dirname(os.path.abspath(args.checkpoint))
    if args.experiment_dir is None:
        eval_subdir = "eval_debug" if args.debug else "eval"
        args.experiment_dir = os.path.join(checkpoint_dir, eval_subdir)

    # Debug mode: override settings for quick smoketest
    if args.debug:
        print("=" * 60)
        print("DEBUG MODE: Running quick smoketest")
        print("=" * 60)
        args.samplers = ["euler", "implicit_broyden"]
        args.num_steps = [4]
        args.max_iters = [5]
        args.num_samples = 64
        args.batch_size = 64
        print(f"  experiment_dir: {args.experiment_dir}")
        print(f"  samplers: {args.samplers}")
        print(f"  num_steps: {args.num_steps}")
        print(f"  max_iters: {args.max_iters}")
        print(f"  num_samples: {args.num_samples}")
        print(f"  batch_size: {args.batch_size}")
        print("=" * 60)

    # Load model config from checkpoint directory
    model_config = load_model_config(args.checkpoint)

    # Use config values as defaults, allow command-line overrides
    if model_config:
        architecture = args.architecture or model_config.get("architecture")
        image_size = args.image_size or model_config.get("image_size")

        # Try to get real_images path from config if not provided
        if args.real_images is None:
            data_root = model_config.get("data_root", "")
            if data_root:
                # Use test subdirectory for real images (evaluation)
                real_images_path = os.path.join(data_root, "test")
                if os.path.exists(real_images_path):
                    print(f"Using real images from config: {real_images_path}")
                else:
                    real_images_path = data_root
            else:
                raise ValueError(
                    "--real_images is required when model_config.json doesn't contain data_root"
                )
        else:
            real_images_path = args.real_images

        print(f"Model config: architecture={architecture}, image_size={image_size}")
    else:
        # No config file, require command-line args or use defaults
        architecture = args.architecture or "unet"
        image_size = args.image_size or 256

        if args.real_images is None:
            raise ValueError(
                "--real_images is required when model_config.json is not found"
            )
        real_images_path = args.real_images

        print(
            "Warning: No model_config.json found, using command-line args or defaults"
        )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    run_evaluation(
        checkpoint_path=args.checkpoint,
        experiment_dir=args.experiment_dir,
        real_images_path=real_images_path,
        samplers=args.samplers,
        num_steps_list=args.num_steps,
        max_iters_list=args.max_iters,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        architecture=architecture,
        image_size=image_size,
        device=device,
        save_sample_grids=not args.no_sample_grids,
        skip_existing=not args.no_skip_existing,
        lipschitz_batches=args.lipschitz_batches,
        plot_dir=args.plot_dir,
    )
