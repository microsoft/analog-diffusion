import os
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import glob
from torchvision import transforms
from PIL import Image
import torch
import numpy as np
from diffusers import AutoencoderKL
import argparse


from adm.utils.data_utils.data_processing import (
    split_dataset_from_dataset,
)

from adm_lean.utils.latent import (
    precompute_latents,
    LatentDataset,
)


class ButterfliesDataset(Dataset):
    def __init__(self, root_dir: str, transform=None, train_split: bool = True):
        """
        Smithsonian Butterflies Dataset loader
        Args:
            root_dir: Path to dataset root (should contain train/ and test/ folders)
            transform: Optional transform to be applied on images
            train_split: True for train split, False for test split
        """
        self.root_dir = root_dir
        self.transform = transform
        self.train_split = train_split

        # Determine which split to load
        split_dir = "train" if train_split else "test"
        self.split_path = os.path.join(root_dir, split_dir)

        print(
            f"Loading Smithsonian Butterflies {'train' if train_split else 'test'} dataset from {self.split_path}..."
        )

        # Find all image files
        self.image_paths = []
        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            self.image_paths.extend(
                glob.glob(os.path.join(self.split_path, "**", ext), recursive=True)
            )

        assert len(self.image_paths) > 0, f"No images found in {self.split_path}"
        print(f"Found {len(self.image_paths)} images in {split_dir} split")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return {"image": image, "path": img_path}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare Butterflies dataset")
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
        "--data_root",
        type=str,
        default=None,
        help="Path to existing dataset root (for encoding without download)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="Batch size for encoding (default: 128)",
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=1.0,
        help="Train/test split ratio (default: 1.0)",
    )
    parser.add_argument(
        "--include_flips",
        action="store_true",
        default=False,
        help="Include horizontal flip augmentation (default: False)",
    )

    args = parser.parse_args()

    args.data_dir = os.path.join(args.data_dir, "butterflies")

    # Determine which data directory to use
    if args.data_root is not None:
        # Use existing dataset for encoding
        data_dir = args.data_root
    else:
        # Download to data_dir
        data_dir = args.data_dir
        # Load dataset
        print("Loading Smithsonian Butterflies dataset...")
        dataset = load_dataset("huggan/smithsonian_butterflies_subset", split="train")
        print("Dataset structure:")
        print(dataset)

        # Split and save dataset
        # Here we use all data for training and testing since the dataset is only 1k samples
        split_dataset_from_dataset(
            dataset,
            target_dir=data_dir,
            train_ratio=args.train_ratio,
            use_class_folders=True,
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
