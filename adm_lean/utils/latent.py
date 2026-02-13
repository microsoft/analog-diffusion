# =============================================================================
# Pre-encoded Latent Dataset
# =============================================================================

import os

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from diffusers import AutoencoderKL
from tqdm import tqdm


class LatentDataset(Dataset):
    """
    Dataset that loads pre-encoded latents from disk.
    Supports both single-file (.pt with all latents) and multi-file formats.
    """

    def __init__(self, latent_path: str):
        """
        Args:
            latent_path: Either a .pt file containing all latents, or a directory with individual .pt files
        """
        if latent_path.endswith(".pt"):
            # Single file mode - load all latents into memory
            print(f"Loading latents from single file: {latent_path}")
            self.latents = torch.load(
                latent_path, map_location="cpu", weights_only=True
            )
            self.mode = "single_file"
        else:
            # Directory mode - load individual files
            self.latent_dir = latent_path
            self.latent_files = sorted(
                [f for f in os.listdir(latent_path) if f.endswith(".pt")]
            )
            if len(self.latent_files) == 0:
                raise ValueError(f"No .pt files found in {latent_path}")
            self.mode = "multi_file"

    def __len__(self) -> int:
        if self.mode == "single_file":
            return len(self.latents)
        return len(self.latent_files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        if self.mode == "single_file":
            return {"latent": self.latents[idx]}
        latent_path = os.path.join(self.latent_dir, self.latent_files[idx])
        latent = torch.load(latent_path, map_location="cpu", weights_only=True)
        return {"latent": latent}


def precompute_latents(
    image_dir: str,
    output_path: str,
    vae: AutoencoderKL,
    image_size: int = 256,
    batch_size: int = 128,
    device: torch.device = torch.device("cuda"),
    vae_scale_factor: float = 0.18215,
    use_fp16: bool = True,
    resize_mode: str = "center_crop",
    include_flips: bool = False,
) -> None:
    """
    Pre-encode all images to latents and save to a single file.
    Optimized for speed with fp16 and large batches.

    Args:
        image_dir: Directory containing images (ImageFolder structure with class subfolders)
        output_path: Path to save latent tensor file (.pt)
        vae: Pretrained VAE for encoding
        image_size: Size to resize images to
        batch_size: Batch size for encoding (use large values for fast GPUs)
        device: Device to run VAE on
        vae_scale_factor: VAE scaling factor
        use_fp16: Use FP16 for faster encoding
        include_flips: If True, also encode horizontally-flipped images and
            save the doubled dataset under a separate "_augmented" name.
    """
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if resize_mode == "center_crop":
        transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )
    elif resize_mode == "naive":
        transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )
    else:
        raise ValueError(f"Unsupported resize_mode: {resize_mode}")

    dataset = ImageFolder(image_dir, transform=transform)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=16,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
    )

    vae = vae.to(device)
    vae.eval()

    print(f"Pre-encoding {len(dataset)} images to latents...")
    print(f"Batch size: {batch_size}")
    print(f"Output file: {output_path}")
    if include_flips:
        print("Horizontal-flip augmentation enabled (dataset will be doubled)")
    if use_fp16 and device.type == "cuda":
        print("Using FP16 autocast for VAE encoding (faster)")

    all_latents = []
    all_latents_flipped = []
    with torch.no_grad():
        for batch, _ in tqdm(dataloader, desc="Encoding"):
            batch = batch.to(device)

            # Use autocast for fp16 without modifying model weights
            with torch.cuda.amp.autocast(enabled=use_fp16 and device.type == "cuda"):
                latent_dist = vae.encode(batch).latent_dist
                latents = latent_dist.sample() * vae_scale_factor

            # Store as fp32 for training stability
            all_latents.append(latents.float().cpu())

            if include_flips:
                batch_flipped = torch.flip(batch, dims=[-1])  # horizontal flip
                with torch.cuda.amp.autocast(
                    enabled=use_fp16 and device.type == "cuda"
                ):
                    latent_dist_flip = vae.encode(batch_flipped).latent_dist
                    latents_flip = latent_dist_flip.sample() * vae_scale_factor
                all_latents_flipped.append(latents_flip.float().cpu())

    # Concatenate all latents and save as single file
    all_latents = torch.cat(all_latents, dim=0)
    torch.save(all_latents, output_path)

    print(f"Saved {len(all_latents)} latent tensors to {output_path}")
    print(f"Latent shape: {all_latents[0].shape}")
    print(f"File size: {os.path.getsize(output_path) / 1e6:.1f} MB")

    # Save augmented (original + flipped) dataset under a separate name
    if include_flips:
        all_latents_flipped = torch.cat(all_latents_flipped, dim=0)
        augmented = torch.cat([all_latents, all_latents_flipped], dim=0)

        base, ext = os.path.splitext(output_path)
        augmented_path = f"{base}_augmented{ext}"
        torch.save(augmented, augmented_path)

        print(f"Saved {len(augmented)} augmented latent tensors to {augmented_path}")
        print(f"Augmented file size: {os.path.getsize(augmented_path) / 1e6:.1f} MB")
