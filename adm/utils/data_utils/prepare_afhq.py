import kagglehub
import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import glob
import argparse

import os
import shutil
import random
from pathlib import Path
from typing import List, Tuple

from adm.utils.data_utils.data_processing import (
    split_dataset_from_files,
)

from adm_lean.utils.latent import (
    precompute_latents,
    LatentDataset,
)


class AFHQDataset(Dataset):
    def __init__(self, root_dir, transform=None, train_split=True, class_name=None):
        """
        AFHQ Dataset loader
        Args:
            root_dir: Path to dataset root
            transform: Optional transform to be applied on images
            split: 'train' or 'val' (if available)
        """
        self.transform = transform

        root_dir = os.path.join(root_dir, "train" if train_split else "test")

        if class_name is not None:
            assert class_name in [
                "cat",
                "dog",
                "wild",
            ], "Invalid AFHQ subclass. Choose from 'cat', 'dog', or 'wild'."
            root_dir = os.path.join(root_dir, class_name)
        self.root_dir = root_dir

        print(f"Loading AFHQ dataset from {root_dir}...")

        # Find all image files (assuming jpg/png format)
        self.image_paths = []
        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            self.image_paths.extend(
                glob.glob(os.path.join(root_dir, "**", ext), recursive=True)
            )

        assert len(self.image_paths) > 0, f"No images found in {root_dir}."
        print(f"Found {len(self.image_paths)} images in {root_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return {"image": image, "path": img_path}


def create_dataloader(dataset_path, batch_size=32, image_size=512, num_workers=4):
    """Create DataLoader for AFHQ dataset"""

    # Define transforms
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]
            ),  # Normalize to [-1, 1]
        ]
    )

    # Create dataset
    dataset = AFHQDataset(dataset_path, transform=transform)

    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    return dataloader, dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare AFHQ dataset")

    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="Path to existing dataset root (for encoding without download)",
    )

    parser.add_argument(
        "--encode_latents",
        action="store_true",
        help="Encode images to latents using VAE",
    )
    parser.add_argument(
        "--res",
        type=int,
        default=256,
        help="Image resolution (default: 256)",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./blob/datasets",
        help="Dataset directory (for download)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="Batch size for encoding (default: 256)",
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.8,
        help="Train/test split ratio (default: 0.8)",
    )
    parser.add_argument(
        "--include_flips",
        action="store_true",
        default=False,
        help="Include horizontal flip augmentation (default: False)",
    )

    args = parser.parse_args()
    args.data_dir = os.path.join(args.data_dir, "afhq")

    # Determine which data directory to use
    if args.data_root is not None:
        # Use existing dataset for encoding
        data_dir = args.data_root
    else:
        # Download to data_dir
        data_dir = args.data_dir
        # Download latest version
        path = kagglehub.dataset_download("dimensi0n/afhq-512")

        print("Path to dataset files:", path)
        split_dataset_from_files(
            source_root=path,
            target_root=data_dir,
            train_ratio=args.train_ratio,
            random_seed=42,
        )

        # Create DataLoader
        print("\nCreating DataLoader...")
        dataloader, dataset = create_dataloader(
            data_dir, batch_size=16, image_size=args.res
        )
        # Test the dataloader
        print(f"Dataset size: {len(dataset)}")
        print(f"Number of batches: {len(dataloader)}")

        # Load a sample batch
        sample_batch = next(iter(dataloader))
        print(f"Batch image shape: {sample_batch['image'].shape}")
        print(
            f"Image value range: [{sample_batch['image'].min():.3f}, {sample_batch['image'].max():.3f}]"
        )

    # Encode dataset with VAE
    if args.encode_latents:
        print("=== Encoding Dataset with VAE ===")

        from diffusers import AutoencoderKL

        # Load VAE model
        vae = AutoencoderKL.from_pretrained(
            "stabilityai/sd-vae-ft-mse",
            torch_dtype=torch.float32,
        )

        # Encode images to latents
        output_path = os.path.join(data_dir, f"train_latents_{args.res}.pt")
        precompute_latents(
            image_dir=os.path.join(data_dir, "train"),
            output_path=output_path,
            vae=vae,
            image_size=args.res,
            batch_size=args.batch_size,
            include_flips=args.include_flips,
        )

        # Test the latent dataset
        print("\n=== Testing Latent Dataset ===")

        if args.include_flips:
            output_path = output_path.replace(".pt", "_augmented.pt")

        latent_train_dataset = LatentDataset(output_path)
        train_dataloader = DataLoader(latent_train_dataset, batch_size=16, shuffle=True)

        print(f"Latent train dataset size: {len(latent_train_dataset)}")

        # Test loading a batch
        train_batch = next(iter(train_dataloader))
        print(f"Latent shape: {train_batch['latent'].shape}")
        print(
            f"Latent range: [{train_batch['latent'].min():.3f}, {train_batch['latent'].max():.3f}]"
        )
