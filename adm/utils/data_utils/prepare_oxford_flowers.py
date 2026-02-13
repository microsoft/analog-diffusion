import os
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import glob
from torchvision import transforms
from torchvision.datasets import Flowers102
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


class OxfordFlowersDataset(Dataset):
    def __init__(self, root_dir: str, transform=None, train_split: bool = True):
        """
        Oxford Flowers Dataset loader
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
            f"Loading Oxford Flowers {'train' if train_split else 'test'} dataset from {self.split_path}..."
        )

        # Find all image files
        self.image_paths = []
        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            self.image_paths.extend(
                glob.glob(os.path.join(self.split_path, "**", ext), recursive=True)
            )

        assert len(self.image_paths) > 0, f"No images found in {self.split_path}."
        print(f"Found {len(self.image_paths)} images in {split_dir} split")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return {"image": image, "path": img_path}


def get_transform(image_size: int, train: bool = True):
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def download_oxford_flowers_torchvision(
    data_dir: str = "./blob/datasets/flowers",
    use_class_folders: bool = True,
    train_ratio: float = 0.8,
) -> str:
    """
    Download Oxford Flowers 102 dataset using torchvision (avoids HuggingFace rate limits).

    Args:
        data_dir: Target directory to save the dataset
        use_class_folders: If True, create class subfolders for ImageFolder compatibility
        train_ratio: Fraction of data to use for training (default: 0.8)

    Returns:
        Path to the dataset directory
    """
    import shutil
    import random

    print("Downloading Oxford Flowers 102 via torchvision...")

    # Download the dataset (this caches the files)
    cache_dir = os.path.join(data_dir, ".cache")
    _ = Flowers102(root=cache_dir, split="train", download=True)

    # The images are stored in .cache/flowers-102/jpg/
    jpeg_dir = os.path.join(cache_dir, "flowers-102", "jpg")

    if not os.path.exists(jpeg_dir):
        raise FileNotFoundError(f"Expected JPEG directory not found at {jpeg_dir}")

    # Get all image files
    image_files = sorted([f for f in os.listdir(jpeg_dir) if f.endswith(".jpg")])
    print(f"Found {len(image_files)} images in {jpeg_dir}")

    # Create output directories
    if use_class_folders:
        train_dir = os.path.join(data_dir, "train", "0")
        test_dir = os.path.join(data_dir, "test", "0")
    else:
        train_dir = os.path.join(data_dir, "train")
        test_dir = os.path.join(data_dir, "test")

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    # Custom train/test split
    random.seed(42)
    shuffled_files = image_files.copy()
    random.shuffle(shuffled_files)

    split_idx = int(len(shuffled_files) * train_ratio)
    train_files = shuffled_files[:split_idx]
    test_files = shuffled_files[split_idx:]

    print(f"Train images: {len(train_files)}")
    print(f"Test images: {len(test_files)}")

    # Check existing files
    existing_train = (
        {f for f in os.listdir(train_dir) if f.endswith(".jpg")}
        if os.path.exists(train_dir)
        else set()
    )
    existing_test = (
        {f for f in os.listdir(test_dir) if f.endswith(".jpg")}
        if os.path.exists(test_dir)
        else set()
    )

    # Copy train files
    print("Copying training images...")
    skipped_train = 0
    for filename in tqdm(train_files, desc="Train images"):
        if filename in existing_train:
            skipped_train += 1
            continue
        src = os.path.join(jpeg_dir, filename)
        dst = os.path.join(train_dir, filename)
        shutil.copy2(src, dst)

    # Copy test files
    print("Copying test images...")
    skipped_test = 0
    for filename in tqdm(test_files, desc="Test images"):
        if filename in existing_test:
            skipped_test += 1
            continue
        src = os.path.join(jpeg_dir, filename)
        dst = os.path.join(test_dir, filename)
        shutil.copy2(src, dst)

    if skipped_train > 0 or skipped_test > 0:
        print(f"Skipped {skipped_train} existing train images")
        print(f"Skipped {skipped_test} existing test images")

    print(f"Dataset saved to {data_dir}")
    print(f"Train images: {len(train_files)}")
    print(f"Test images: {len(test_files)}")

    return data_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare Oxford Flowers dataset")
    parser.add_argument(
        "--encode_latents",
        action="store_true",
        help="Encode images to latents using VAE",
    )
    parser.add_argument(
        "--save_preprocessed",
        action="store_true",
        help="Save preprocessed dataset",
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
        default=0.8,
        help="Train/test split ratio (default: 0.8)",
    )
    parser.add_argument(
        "--include_flips",
        action="store_true",
        default=False,
        help="Include horizontal flip augmentation (default: False)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="torchvision",
        choices=["torchvision", "huggingface"],
        help="Download source: torchvision or huggingface (default: torchvision)",
    )

    args = parser.parse_args()
    args.data_dir = os.path.join(args.data_dir, "flowers")

    # Determine which data directory to use
    if args.data_root is not None:
        # Use existing dataset for encoding
        data_dir = args.data_root
    else:
        # Download to data_dir
        data_dir = args.data_dir
        if args.source == "torchvision":
            download_oxford_flowers_torchvision(
                data_dir=data_dir, use_class_folders=True, train_ratio=args.train_ratio
            )
        else:
            # Load dataset from HuggingFace (may hit rate limits)
            dataset = load_dataset("Voxel51/OxfordFlowers102")
            # The second half of the datset are segmented images, we only want the real ones
            dataset = dataset["train"].select(range(8000))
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
