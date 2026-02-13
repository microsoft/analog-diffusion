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
import matplotlib.pyplot as plt

import os
import shutil
import random
from pathlib import Path
from typing import List, Tuple


def get_image_files(directory: str) -> List[str]:
    """Get all image files from a directory."""
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    image_files = []

    for file in os.listdir(directory):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            image_files.append(file)

    return sorted(image_files)


def split_files(
    files: List[str], train_ratio: float = 0.8
) -> Tuple[List[str], List[str]]:
    """Split files into train and test sets."""
    random.shuffle(files)
    split_idx = int(len(files) * train_ratio)
    return files[:split_idx], files[split_idx:]


def copy_files(source_dir: str, target_dir: str, files: List[str]) -> None:
    """Copy files from source to target directory."""
    os.makedirs(target_dir, exist_ok=True)

    for file in tqdm(files, desc="Copying files"):
        source_path = os.path.join(source_dir, file)
        target_path = os.path.join(target_dir, file)
        shutil.copy2(source_path, target_path)


def detect_dataset_structure(source_root: str) -> List[str]:
    """Detect if dataset has class subdirectories or flat structure.

    Returns:
        List of class names if class structure detected, empty list if flat structure
    """
    if not os.path.exists(source_root):
        return []

    # Get all subdirectories
    subdirs = []
    direct_images = get_image_files(source_root)

    for item in os.listdir(source_root):
        item_path = os.path.join(source_root, item)
        if os.path.isdir(item_path):
            # Check if this subdirectory contains images
            if get_image_files(item_path):
                subdirs.append(item)

    # If we have both subdirectories with images AND direct images, prefer subdirectories
    # If we only have direct images, use flat structure
    # If we only have subdirectories with images, use class structure

    if subdirs and len(subdirs) > 1:  # Multiple class directories found
        return sorted(subdirs)
    elif direct_images and not subdirs:  # Only direct images, no class directories
        return []
    elif len(subdirs) == 1 and direct_images:  # Mixed structure, prefer flat
        return []
    elif len(subdirs) == 1:  # Single subdirectory with images
        return subdirs
    else:
        return []


def split_dataset_from_files(
    source_root: str,
    target_root: str,
    train_ratio: float = 0.8,
    random_seed: int = 42,
    classes: List[str] = None,
    force_overwrite: bool = False,
) -> None:
    """
    Split dataset into train/test splits. Handles both class-based and flat directory structures.
    Use whenever the dataset is stored as files on disk otherwise use split_dataset_from_dataset.

    Args:
        source_root: Path to source dataset (either with class subdirectories or images directly)
        target_root: Path where split dataset will be created
        train_ratio: Fraction of data to use for training (default: 0.8)
        random_seed: Random seed for reproducibility
        classes: List of class names to look for (if None, auto-detect or use flat structure)
        force_overwrite: If True, skip confirmation prompt for existing target directory
    """

    # Check if source exists
    if not os.path.exists(source_root):
        raise FileNotFoundError(f"Source path {source_root} does not exist!")

    # Check if target already exists and ask for confirmation (unless forced)
    if os.path.exists(target_root) and not force_overwrite:
        print(
            "Target directory already exists. Skipping split. Set force_overwrite=True to overwrite."
        )
        return
        # try:
        #     response = input(
        #         f"Target directory {target_root} already exists. Continue? (y/N): "
        #     )
        #     if response.lower() != "y":
        #         print("Operation aborted by user.")
        #         return
        # except (KeyboardInterrupt, EOFError):
        #     print("\nOperation aborted.")
        #     return

    # Set random seed for reproducibility
    random.seed(random_seed)

    # Auto-detect dataset structure if classes not provided
    if classes is None:
        classes = detect_dataset_structure(source_root)

    # Determine if we have a class-based structure
    has_classes = len(classes) > 0

    if has_classes:
        # Create target directory structure with classes
        for split in ["train", "test"]:
            for class_name in classes:
                os.makedirs(os.path.join(target_root, split, class_name), exist_ok=True)

        print(f"Splitting class-based dataset from {source_root} to {target_root}")
        print(f"Classes: {', '.join(classes)}")
    else:
        # Create simple train/test structure
        for split in ["train", "test"]:
            os.makedirs(os.path.join(target_root, split), exist_ok=True)

        print(f"Splitting flat dataset from {source_root} to {target_root}")

    print(f"Train ratio: {train_ratio}, Test ratio: {1-train_ratio}")
    print("-" * 60)

    total_train = 0
    total_test = 0

    if has_classes:
        # Process each class
        for class_name in classes:
            source_class_dir = os.path.join(source_root, class_name)

            if not os.path.exists(source_class_dir):
                print(
                    f"Warning: Class directory {source_class_dir} not found, skipping..."
                )
                continue

            # Get all image files for this class
            image_files = get_image_files(source_class_dir)

            if not image_files:
                print(f"Warning: No images found in {source_class_dir}, skipping...")
                continue

            # Split files
            train_files, test_files = split_files(image_files, train_ratio)

            # Copy train files
            train_target_dir = os.path.join(target_root, "train", class_name)
            copy_files(source_class_dir, train_target_dir, train_files)

            # Copy test files
            test_target_dir = os.path.join(target_root, "test", class_name)
            copy_files(source_class_dir, test_target_dir, test_files)

            # Update counters
            total_train += len(train_files)
            total_test += len(test_files)

            # Print statistics for this class
            print(
                f"{class_name:>4}: {len(image_files):>5} total -> "
                f"{len(train_files):>4} train, {len(test_files):>4} test"
            )
    else:
        # Handle flat directory structure
        image_files = get_image_files(source_root)

        if not image_files:
            print(f"Warning: No images found in {source_root}")
            return

        # Split files
        train_files, test_files = split_files(image_files, train_ratio)

        # Copy train files
        train_target_dir = os.path.join(target_root, "train")
        copy_files(source_root, train_target_dir, train_files)

        # Copy test files
        test_target_dir = os.path.join(target_root, "test")
        copy_files(source_root, test_target_dir, test_files)

        # Update counters
        total_train += len(train_files)
        total_test += len(test_files)

        # Print statistics
        print(
            f"Total: {len(image_files):>5} images -> "
            f"{len(train_files):>4} train, {len(test_files):>4} test"
        )

    print("-" * 60)
    print(
        f"Total: {total_train + total_test:>5} images -> "
        f"{total_train:>4} train, {total_test:>4} test"
    )
    print(f"Split completed successfully!")


def split_dataset_from_dataset(ds, target_dir, train_ratio=0.8, use_class_folders=False):
    """
    Split and save the dataset to train/test directories.
    Use this whenever the dataset is loaded via datasets library otherwise use split_dataset_from_files.

    Args:
        ds: Dataset or DatasetDict from the datasets library
        target_dir: Target directory to save the split dataset
        train_ratio: Fraction of data to use for training (default: 0.8)
        use_class_folders: If True, create class subfolders (e.g., train/0/) for ImageFolder compatibility
    """
    # Handle both Dataset and DatasetDict objects
    if hasattr(ds, "keys"):  # DatasetDict
        dataset = ds["train"] if "train" in ds else ds[list(ds.keys())[0]]
    else:  # Single Dataset
        dataset = ds

    # Create output directories
    # If use_class_folders is True, create a "0" subfolder for ImageFolder compatibility
    if use_class_folders:
        train_dir = os.path.join(target_dir, "train", "0")
        test_dir = os.path.join(target_dir, "test", "0")
    else:
        train_dir = os.path.join(target_dir, "train")
        test_dir = os.path.join(target_dir, "test")

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    print(f"Total images: {len(dataset)}")
    if use_class_folders:
        print(f"Using class folder structure for ImageFolder compatibility")

    # Split dataset into train/test with specified ratio
    all_indices = list(range(len(dataset)))
    
    if train_ratio == 1.0:
        # Use all data for both train and test
        train_indices = all_indices
        test_indices = all_indices
        print("Using all data for training and testing.")
    else:
        train_indices, test_indices = train_test_split(
            all_indices, test_size=1 - train_ratio, random_state=42
        )

    print(f"Train images: {len(train_indices)}")
    print(f"Test images: {len(test_indices)}")

    # Check existing files
    existing_train = set()
    existing_test = set()
    if os.path.exists(train_dir):
        existing_train = {f for f in os.listdir(train_dir) if f.endswith(".jpg")}
    if os.path.exists(test_dir):
        existing_test = {f for f in os.listdir(test_dir) if f.endswith(".jpg")}

    print(f"Found {len(existing_train)} existing train images")
    print(f"Found {len(existing_test)} existing test images")

    # Save train images
    print("Saving training images...")
    skipped_train = 0
    for i, idx in enumerate(tqdm(train_indices, desc="Train images")):
        filename = f"{idx}.jpg"
        if filename in existing_train:
            skipped_train += 1
            continue

        image = dataset[idx]["image"]
        # Convert to RGB if not already (handles palette mode and other formats)
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(os.path.join(train_dir, filename))

    # Save test images
    print("Saving test images...")
    skipped_test = 0
    for i, idx in enumerate(tqdm(test_indices, desc="Test images")):
        filename = f"{idx}.jpg"
        if filename in existing_test:
            skipped_test += 1
            continue

        image = dataset[idx]["image"]
        # Convert to RGB if not already (handles palette mode and other formats)
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(os.path.join(test_dir, filename))

    print(f"Skipped {skipped_train} existing train images")
    print(f"Skipped {skipped_test} existing test images")

    print("Dataset split complete!")
    print(f"Train images saved to: {train_dir}")
    print(f"Test images saved to: {test_dir}")
    return os.path.split(train_dir)[0] if use_class_folders else target_dir

