"""
Latent Flow Matching Training Script
=====================================
Unified training script supporting multiple datasets (AFHQ, Oxford Flowers 102)
and model architectures (UNet2DModel, DiT).

Uses a pretrained VAE for latent space encoding/decoding.
"""

import argparse
import json
import os
from datetime import datetime
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from diffusers import AutoencoderKL
from tqdm import tqdm


from utils.models import (
    create_model,
    get_dit,
    get_mixer,
    load_model_from_checkpoint,
    EMA,
    get_param_groups,
)
from utils.latent import LatentDataset, precompute_latents
from utils.flow_matching import LatentFlowMatching


# =============================================================================
# Training Loop
# =============================================================================


def validate_model_config(
    model: nn.Module,
    latent_shape: "tuple[int, int, int]",
    device: torch.device,
) -> None:
    """
    Validate that model configuration matches the latent space dimensions.

    Args:
        model: Model to validate (UNet2DModel or DiTWrapper)
        latent_shape: Expected (C, H, W) shape of latents
        device: Device to run validation on
    """
    latent_c, latent_h, _ = latent_shape

    # Get model config based on type
    if hasattr(model, "dit"):
        # DiT model
        in_channels = model.dit.in_channels
        out_channels = model.dit.out_channels
        sample_size = model.dit.input_size
    elif hasattr(model, "mixer"):
        # MLPMixer model
        in_channels = model.mixer.in_channels
        out_channels = model.mixer.out_channels
        sample_size = model.mixer.input_size
    elif hasattr(model, "config"):
        # UNet2DModel
        in_channels = model.config.in_channels
        out_channels = model.config.out_channels
        sample_size = model.config.sample_size
    else:
        raise ValueError("Unknown model type")

    # Check channel dimensions
    if in_channels != latent_c:
        raise ValueError(
            f"Model in_channels ({in_channels}) doesn't match "
            f"latent channels ({latent_c}). SD VAE uses 4 latent channels."
        )
    if out_channels != latent_c:
        raise ValueError(
            f"Model out_channels ({out_channels}) doesn't match "
            f"latent channels ({latent_c}). SD VAE uses 4 latent channels."
        )

    # Check spatial dimensions
    if sample_size != latent_h:
        print(
            f"Warning: Model sample_size ({sample_size}) doesn't match "
            f"latent height ({latent_h}). This may still work but is not optimal."
        )

    # Test forward pass
    print("Validating model with test forward pass...")
    model = model.to(device)
    test_input = torch.randn(1, *latent_shape, device=device)
    test_timestep = torch.tensor([500.0], device=device)

    try:
        with torch.no_grad():
            output = model(test_input, test_timestep).sample

        if output.shape != test_input.shape:
            raise ValueError(
                f"Model output shape {output.shape} doesn't match "
                f"input shape {test_input.shape}"
            )
        print(f"  ✓ Forward pass successful: {test_input.shape} -> {output.shape}")
    except Exception as e:
        raise RuntimeError(f"Model forward pass failed: {e}") from e

    # Check model capacity
    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"  ✓ Total parameters: {num_params:,}")
    print(f"  ✓ Trainable parameters: {trainable_params:,}")

    # Warn if model seems too small or large
    if num_params < 10_000_000:
        print(
            f"  ⚠ Warning: Model has only {num_params/1e6:.1f}M params. "
            "Consider increasing capacity for better results."
        )
    elif num_params > 500_000_000:
        print(
            f"  ⚠ Warning: Model has {num_params/1e6:.1f}M params. "
            "This may be slow to train."
        )

    print("Model validation passed!")
    print("-" * 50)


def train_latent_flow_matching_from_cache(
    latent_dataloader,  # Yields batches of pre-encoded latents
    model: nn.Module,
    vae: AutoencoderKL,  # Only needed for decoding samples
    num_steps: int = 100000,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    betas: tuple = (0.9, 0.999),
    device: torch.device = torch.device("cuda"),
    log_every: int = 100,
    sample_every: int = 1000,
    save_every: int = 5000,
    checkpoint_dir: str = "checkpoints",
    num_sample_steps: int = 50,
    use_ema: bool = True,
    ema_decay: float = 0.9999,
    architecture: str = "unet",
    image_size: int = 256,
    dataset: str = "unknown",
    data_root: str = "",
    timestep_sampling: str = "uniform",
):
    """
    Train a latent flow matching model from pre-encoded latents.
    Much faster than encoding on-the-fly.

    Args:
        latent_dataloader: DataLoader yielding latent batches of shape (B, 4, H, W)
        model: Model to train (UNet2DModel or DiTWrapper)
        vae: Pretrained VAE for decoding samples (not used during training)
        num_steps: Number of training steps
        lr: Learning rate
        weight_decay: Weight decay for AdamW
        device: Device to train on
        log_every: Log loss every N steps
        sample_every: Generate samples every N steps
        save_every: Save checkpoint every N steps
        checkpoint_dir: Directory to save checkpoints
        num_sample_steps: Number of steps for sampling
        use_ema: Whether to use Exponential Moving Average of weights
        ema_decay: EMA decay rate (higher = slower updates, more smoothing)
        architecture: Model architecture name (e.g., 'unet', 'dit-s/2', 'dit-b/4')
        image_size: Image size used for training
        dataset: Dataset name
        data_root: Path to dataset
    """
    from torchvision.utils import save_image

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(f"{checkpoint_dir}/samples", exist_ok=True)

    # Save model config for later use (e.g., in eval.py)
    model_config = {
        "architecture": architecture,
        "image_size": image_size,
        "latent_size": image_size // 8,
        "latent_channels": 4,
        "dataset": dataset,
        "data_root": data_root,
        "use_ema": use_ema,
        "ema_decay": ema_decay,
        "num_steps": num_steps,
        "lr": lr,
        "weight_decay": weight_decay,
        "created_at": datetime.now().isoformat(),
    }
    config_path = os.path.join(checkpoint_dir, "model_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(model_config, f, indent=2)
    print(f"Saved model config to: {config_path}")

    model = model.to(device)
    vae = vae.to(device)
    vae.eval()
    vae.requires_grad_(False)

    flow_matching = LatentFlowMatching(model, vae, timestep_sampling=timestep_sampling)

    # Use parameter groups to exclude biases, LayerNorm, and pos_embed from weight decay
    param_groups = get_param_groups(model, weight_decay)
    optimizer = AdamW(param_groups, lr=lr, betas=betas)

    scheduler = CosineAnnealingLR(optimizer, T_max=num_steps, eta_min=lr * 0.01)

    # Initialize EMA
    ema = EMA(model, decay=ema_decay) if use_ema else None

    global_step = 0
    running_loss = 0.0

    # Get latent shape from first batch
    sample_batch = next(iter(latent_dataloader))
    if isinstance(sample_batch, (list, tuple)):
        sample_batch = sample_batch[0]
    elif isinstance(sample_batch, dict):
        sample_batch = sample_batch["latent"]
    latent_shape = sample_batch.shape[1:]  # (4, H, W)

    # Validate model configuration
    validate_model_config(model, latent_shape, device)

    print(
        f"Training Latent Flow Matching with {architecture.upper()} (from cached latents)"
    )
    print(f"  Latent shape: {latent_shape}")
    print(f"  Total steps: {num_steps}")
    print(f"  Batch size: {sample_batch.shape[0]}")
    print(f"  Learning rate: {lr}")
    print(f"  EMA: {use_ema} (decay={ema_decay})" if use_ema else "  EMA: disabled")
    print("-" * 50)

    # Initialize logging
    log_file = f"{checkpoint_dir}/training_log.json"
    training_log = {
        "config": {
            "latent_shape": list(latent_shape),
            "num_steps": num_steps,
            "lr": lr,
            "weight_decay": weight_decay,
            "batch_size": sample_batch.shape[0],
            "total_steps": num_steps,
            "model_params": sum(p.numel() for p in model.parameters()),
            "start_time": datetime.now().isoformat(),
            "mode": "cached_latents",
            "use_ema": use_ema,
            "ema_decay": ema_decay if use_ema else None,
            "architecture": architecture,
        },
        "losses": [],
    }

    loss_history = []
    best_loss = float("inf")

    # Create infinite data iterator
    def infinite_dataloader():
        while True:
            for batch in latent_dataloader:
                yield batch

    data_iter = infinite_dataloader()
    model.train()

    pbar = tqdm(range(1, num_steps + 1), desc="Training")
    for global_step in pbar:
        batch = next(data_iter)
        if isinstance(batch, (list, tuple)):
            latents = batch[0]
        elif isinstance(batch, dict):
            latents = batch["latent"]
        else:
            latents = batch

        latents = latents.to(device)

        # Use compute_loss_from_latents (no VAE encoding needed!)
        loss = flow_matching.compute_loss_from_latents(latents)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        # Update EMA
        if ema is not None:
            ema.update(model)

        running_loss += loss.item()

        if global_step % log_every == 0:
            avg_loss = running_loss / log_every
            loss_history.append(avg_loss)

            training_log["losses"].append(
                {
                    "step": global_step,
                    "loss": avg_loss,
                    "lr": scheduler.get_last_lr()[0],
                }
            )

            if len(loss_history) > 10:
                recent_avg = sum(loss_history[-10:]) / 10
                older_avg = (
                    sum(loss_history[-20:-10]) / 10
                    if len(loss_history) >= 20
                    else recent_avg
                )
                if len(loss_history) >= 20 and recent_avg > older_avg * 1.1:
                    print(
                        f"\n  ⚠ Warning: Loss appears to be increasing! "
                        f"Recent: {recent_avg:.4f}, Previous: {older_avg:.4f}"
                    )

            if avg_loss < best_loss:
                best_loss = avg_loss

            pbar.set_postfix(
                {
                    "loss": f"{avg_loss:.4f}",
                    "best": f"{best_loss:.4f}",
                    "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                }
            )
            running_loss = 0.0

        if global_step % sample_every == 0:
            model.eval()

            # Sample with EMA weights if available
            if ema is not None:
                ema.apply_shadow(model)

            samples = flow_matching.sample(
                batch_size=16,
                latent_shape=latent_shape,
                num_steps=num_sample_steps,
                device=device,
            )
            samples = samples.clamp(-1, 1)
            samples = (samples + 1) / 2
            save_image(
                samples,
                (
                    f"{checkpoint_dir}/samples/step_{global_step:06d}_ema.png"
                    if ema
                    else f"{checkpoint_dir}/samples/step_{global_step:06d}.png"
                ),
                nrow=4,
            )

            # Restore original weights for continued training
            if ema is not None:
                ema.restore(model)

            model.train()

        if global_step % save_every == 0:
            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "global_step": global_step,
            }
            if ema is not None:
                checkpoint["ema"] = ema.state_dict()
            torch.save(checkpoint, f"{checkpoint_dir}/checkpoint_{global_step:06d}.pt")

            # Periodically save training log
            with open(log_file, "w", encoding="utf-8") as f:
                json.dump(training_log, f, indent=2)

    training_log["end_time"] = datetime.now().isoformat()
    training_log["final_best_loss"] = best_loss
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(training_log, f, indent=2)

    # Save final model (regular weights)
    torch.save(model.state_dict(), f"{checkpoint_dir}/final_model.pt")

    # Save EMA model separately
    if ema is not None:
        ema.apply_shadow(model)
        torch.save(model.state_dict(), f"{checkpoint_dir}/final_model_ema.pt")
        ema.restore(model)
        print(f"Training complete! Best loss: {best_loss:.4f}")
        print(f"Saved EMA model to: {checkpoint_dir}/final_model_ema.pt")
    else:
        print(f"Training complete! Best loss: {best_loss:.4f}")

    print(f"Training log saved to: {log_file}")

    return model, ema


# =============================================================================
# Loading and Sampling from Checkpoint
# =============================================================================


def sample_from_checkpoint(
    checkpoint_path: str,
    num_samples: int = 16,
    num_steps: int = 50,
    batch_size: int = 16,
    output_path: Optional[str] = None,
    architecture: str = "unet",
    vae_model_id: str = "stabilityai/sd-vae-ft-mse",
    latent_size: int = 32,
    latent_channels: int = 4,
    device: torch.device = torch.device("cuda"),
    seed: Optional[int] = None,
    use_midpoint: bool = False,
    use_ema: bool = True,
) -> torch.Tensor:
    """
    Load a trained model from checkpoint and generate samples.

    Args:
        checkpoint_path: Path to the checkpoint file (.pt)
        num_samples: Total number of samples to generate
        num_steps: Number of integration steps for sampling
        batch_size: Batch size for generation
        output_path: Optional path to save generated images (as grid)
        architecture: Model architecture ("unet" or DiT format like "dit-s/2", "dit-b/4")
        vae_model_id: HuggingFace model ID for the VAE
        latent_size: Spatial size of latents (IMAGE_SIZE // 8)
        latent_channels: Number of latent channels (4 for SD VAE)
        device: Device to run generation on
        seed: Random seed for reproducibility
        use_midpoint: Use midpoint method (2nd order) instead of Euler
        use_ema: Whether to use EMA weights if available (default: True)

    Returns:
        Generated images tensor of shape (num_samples, 3, H, W) in [0, 1]
    """
    from torchvision.utils import save_image

    # Set seed if provided
    if seed is not None:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)
        print(f"Using seed: {seed}")

    # Load model
    model, vae = load_model_from_checkpoint(
        checkpoint_path=checkpoint_path,
        architecture=architecture,
        vae_model_id=vae_model_id,
        latent_size=latent_size,
        latent_channels=latent_channels,
        device=device,
        use_ema=use_ema,
    )
    # Create flow matching wrapper
    flow_matching = LatentFlowMatching(model, vae)

    latent_shape = (latent_channels, latent_size, latent_size)

    print(f"\nGenerating {num_samples} samples...")
    print(f"  Integration steps: {num_steps}")
    print(
        f"  Method: {'Midpoint (2nd order)' if use_midpoint else 'Euler (1st order)'}"
    )
    print(f"  Latent shape: {latent_shape}")

    all_samples = []
    num_batches = (num_samples + batch_size - 1) // batch_size

    for i in range(num_batches):
        current_batch_size = min(batch_size, num_samples - i * batch_size)

        if use_midpoint:
            samples = flow_matching.sample_midpoint(
                batch_size=current_batch_size,
                latent_shape=latent_shape,
                num_steps=num_steps,
                device=device,
            )
        else:
            samples = flow_matching.sample(
                batch_size=current_batch_size,
                latent_shape=latent_shape,
                num_steps=num_steps,
                device=device,
            )

        # Normalize to [0, 1]
        samples = samples.clamp(-1, 1)
        samples = (samples + 1) / 2
        all_samples.append(samples.cpu())

        print(f"  Generated batch {i + 1}/{num_batches}")

    all_samples = torch.cat(all_samples, dim=0)

    # Save if output path provided
    if output_path is not None:
        os.makedirs(
            os.path.dirname(output_path) if os.path.dirname(output_path) else ".",
            exist_ok=True,
        )
        nrow = int(num_samples**0.5)
        save_image(all_samples, output_path, nrow=nrow)
        print(f"\nSaved samples to {output_path}")

    print(f"Generated {len(all_samples)} samples with shape {all_samples.shape[1:]}")

    return all_samples


# =============================================================================
# Dataset Configuration
# =============================================================================

DATASET_CONFIGS = {
    "afhq": {
        "default_root": "./blob/datasets/afhq",
        "train_subdir": "train",
        "default_checkpoint_dir": "./blob/models/afhq_latent_flow_matching",
        "description": "Animal Faces HQ dataset",
    },
    "flowers": {
        "default_root": "./blob/datasets/flowers",
        "train_subdir": "train",
        "default_checkpoint_dir": "./blob/models/flowers_latent_flow_matching",
        "description": "Oxford Flowers 102 dataset",
    },
    "butterflies": {
        "default_root": "./blob/datasets/butterflies_v2",
        "train_subdir": "train",
        "default_checkpoint_dir": "./blob/models/butterflies_latent_flow_matching",
        "description": "Butterflies dataset",
        "resize_mode": "naive",  # Use naive resize for butterflies to preserve full shape
    },
}


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train Latent Flow Matching on various datasets",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Dataset selection
    parser.add_argument(
        "--dataset",
        type=str,
        default="afhq",
        choices=list(DATASET_CONFIGS.keys()),
        help="Dataset to train on",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="Root directory for dataset (overrides default)",
    )

    # Model architecture
    parser.add_argument(
        "--architecture",
        type=str,
        default="unet",
        help="Model architecture: 'unet' or DiT format like 'dit-s/2', 'dit-b/4'",
    )

    # Training parameters
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="./blob/models/test_latent_flow_matching",
        help="Directory to save checkpoints (overrides dataset default)",
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=300000,
        help="Number of training steps",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Training batch size",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--beta1",
        type=float,
        default=0.9,
        help="AdamW beta1",
    )
    parser.add_argument(
        "--beta2",
        type=float,
        default=0.999,
        help="AdamW beta2",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=256,
        help="Image size for training",
    )

    # Logging and checkpointing
    parser.add_argument(
        "--log_every",
        type=int,
        default=100,
        help="Log loss every N steps",
    )
    parser.add_argument(
        "--sample_every",
        type=int,
        default=5000,
        help="Generate samples every N steps",
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=50000,
        help="Save checkpoint every N steps",
    )

    # EMA settings
    parser.add_argument(
        "--no_ema",
        action="store_true",
        help="Disable EMA",
    )
    parser.add_argument(
        "--ema_decay",
        type=float,
        default=0.9999,
        help="EMA decay rate",
    )

    # Timestep sampling
    parser.add_argument(
        "--timestep_sampling",
        type=str,
        default="uniform",
        choices=["uniform", "logit_normal"],
        help="Timestep sampling: 'uniform' or 'logit_normal' (as in SD3)",
    )

    parser.add_argument(
        "--augment_flips",
        action="store_true",
        help="Use horizontally-flipped augmentation (doubles the latent dataset)",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode: minimal settings for quick testing",
    )

    args = parser.parse_args()

    # Debug mode: override settings for quick testing
    if args.debug:
        print("=" * 60)
        print("DEBUG MODE: Running with minimal settings")
        print("=" * 60)
        args.num_steps = 100
        args.batch_size = 4
        args.log_every = 10
        args.sample_every = 50
        args.save_every = 100
        args.checkpoint_dir = args.checkpoint_dir.rstrip("/") + "_debug"
        print(f"  num_steps: {args.num_steps}")
        print(f"  batch_size: {args.batch_size}")
        print(f"  log_every: {args.log_every}")
        print(f"  sample_every: {args.sample_every}")
        print(f"  save_every: {args.save_every}")
        print(f"  checkpoint_dir: {args.checkpoint_dir}")
        print("=" * 60)

    # Get dataset configuration
    dataset_config = DATASET_CONFIGS[args.dataset]

    # Configuration
    IMAGE_SIZE = args.image_size
    BATCH_SIZE = args.batch_size
    NUM_STEPS = args.num_steps
    LEARNING_RATE = args.lr
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Latent space parameters (for SD VAE: 8x spatial compression, 4 channels)
    LATENT_SIZE = IMAGE_SIZE // 8  # 32 for 256px images
    LATENT_CHANNELS = 4

    # Paths
    DATA_ROOT = args.data_root or dataset_config["default_root"]
    LATENT_CACHE_FILE = f"{DATA_ROOT}/train_latents_{IMAGE_SIZE}.pt"
    LATENT_CACHE_FILE_AUG = f"{DATA_ROOT}/train_latents_{IMAGE_SIZE}_augmented.pt"

    # Checkpoint directory
    if args.checkpoint_dir:
        CHECKPOINT_DIR = args.checkpoint_dir
    else:
        # Normalize architecture name for directory (e.g., "dit-s/2" -> "dit-s-2")
        arch_suffix = f"_{args.architecture.lower().replace('/', '-')}"
        CHECKPOINT_DIR = dataset_config["default_checkpoint_dir"] + arch_suffix

    # Determine if using DiT or Mixer
    is_dit = args.architecture.upper().startswith("DIT")
    is_mixer = args.architecture.upper().startswith("MIXER")

    print("=" * 60)
    print(f"Latent Flow Matching Training")
    print("=" * 60)
    print(f"Dataset: {args.dataset} ({dataset_config['description']})")
    print(f"Data root: {DATA_ROOT}")
    print(f"Architecture: {args.architecture.upper()}")
    print(f"Checkpoint dir: {CHECKPOINT_DIR}")
    print(f"Device: {DEVICE}")
    print("=" * 60)

    # Load pretrained VAE from Stable Diffusion
    print("\nLoading pretrained VAE...")
    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-vae-ft-mse",
        torch_dtype=torch.float32,
    )
    print(f"VAE parameters: {sum(p.numel() for p in vae.parameters()):,}")

    # =========================================================================
    # Pre-encode latents if not already cached
    # =========================================================================
    # Determine which cache file to use for training
    USE_AUGMENTED = args.augment_flips
    ACTIVE_CACHE = LATENT_CACHE_FILE_AUG if USE_AUGMENTED else LATENT_CACHE_FILE

    if USE_AUGMENTED and not os.path.exists(LATENT_CACHE_FILE_AUG):
        print(f"\nAugmented latents not found at {LATENT_CACHE_FILE_AUG}.")
        print("Pre-encoding images + horizontal flips to latents (one-time setup)...")
        precompute_latents(
            image_dir=f"{DATA_ROOT}/{dataset_config['train_subdir']}",
            output_path=LATENT_CACHE_FILE,
            vae=vae,
            image_size=IMAGE_SIZE,
            batch_size=256,  # Large batch with 80GB VRAM
            device=DEVICE,
            use_fp16=True,  # FP16 for ~2x speedup
            resize_mode=dataset_config.get("resize_mode", "center_crop"),
            include_flips=True,
        )
        print()
    elif not os.path.exists(LATENT_CACHE_FILE):
        print(f"\nPre-encoded latents not found {LATENT_CACHE_FILE}.")
        print("\nPre-encoding images to latents (one-time setup)...")
        precompute_latents(
            image_dir=f"{DATA_ROOT}/{dataset_config['train_subdir']}",
            output_path=LATENT_CACHE_FILE,
            vae=vae,
            image_size=IMAGE_SIZE,
            batch_size=256,  # Large batch with 80GB VRAM
            device=DEVICE,
            use_fp16=True,  # FP16 for ~2x speedup
            resize_mode=dataset_config.get("resize_mode", "center_crop"),
            include_flips=USE_AUGMENTED,
        )
        print()
    else:
        file_size = os.path.getsize(ACTIVE_CACHE) / 1e6
        print(f"Using cached latents from {ACTIVE_CACHE} ({file_size:.1f} MB)")

    # Create model
    print(f"\nCreating {args.architecture.upper()} model...")
    if is_dit:
        model = get_dit(
            name=args.architecture,
            latent_size=LATENT_SIZE,
            latent_channels=LATENT_CHANNELS,
        )
    elif is_mixer:
        model = get_mixer(
            name=args.architecture,
            latent_size=LATENT_SIZE,
            latent_channels=LATENT_CHANNELS,
        )
    else:
        model = create_model(
            architecture=args.architecture,
            model_size="B",  # Not used for unet
            latent_size=LATENT_SIZE,
            latent_channels=LATENT_CHANNELS,
        )
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # =========================================================================
    # Load pre-encoded latents (much faster than loading images!)
    # =========================================================================
    latent_dataset = LatentDataset(ACTIVE_CACHE)
    latent_dataloader = DataLoader(
        latent_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    print(f"\nTraining dataset size: {len(latent_dataset)}")
    print(f"Steps per epoch: {len(latent_dataloader)}")
    print(f"Total training steps: {NUM_STEPS:,}")

    # Train the model using cached latents
    trained_model, ema = train_latent_flow_matching_from_cache(
        latent_dataloader=latent_dataloader,
        model=model,
        vae=vae,
        num_steps=NUM_STEPS,
        lr=LEARNING_RATE,
        betas=(args.beta1, args.beta2),
        device=DEVICE,
        log_every=args.log_every,
        sample_every=args.sample_every,
        save_every=args.save_every,
        checkpoint_dir=CHECKPOINT_DIR,
        num_sample_steps=50,
        use_ema=not args.no_ema,
        ema_decay=args.ema_decay,
        architecture=args.architecture,
        image_size=IMAGE_SIZE,
        dataset=args.dataset,
        data_root=DATA_ROOT,
        timestep_sampling=args.timestep_sampling,
    )
