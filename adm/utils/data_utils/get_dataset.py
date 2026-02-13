import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import wandb
import math

import torch
import torchvision
from torchvision import transforms
from datasets import load_dataset
from sklearn.datasets import make_moons
import random
import sklearn
from matplotlib.path import Path
from torch.utils.data.dataset import Dataset


from adm.utils.data_utils.datasets_2d import DATASETS_2D
from adm.utils.data_utils.prepare_butterflies import ButterfliesDataset
from adm.utils.data_utils.prepare_oxford_flowers import OxfordFlowersDataset
from adm.utils.data_utils.prepare_afhq import AFHQDataset
from adm_lean.utils.latent import LatentDataset


class DictDataset(Dataset):
    """
    Workaround to make torchvision datasets better to handle.
    Torchvision datasets return tuples but want a dict so that we can always acces images as batch["image"].
    There could be more information per sample than just targets, so returning the data as a tuple is not smart.
    """

    def __init__(self, torchvision_dataset):
        super().__init__()
        self.ds = torchvision_dataset

    def __getitem__(self, idx):
        img, target = self.ds[idx]
        return {"image": img, "target": target}

    def __len__(self):
        return len(self.ds)


def get_dataset(
    dataset_name, train, img_width=None, data_dir=None, n_sample=None, plot=False, **kwargs
):
    if dataset_name in DATASETS_2D:
        dataset = DATASETS_2D[dataset_name](n_sample=n_sample, **kwargs)
        sample_shape = (2,)
    elif dataset_name == "butterflies":
        dataset = get_butterflies(img_width, train, data_dir, **kwargs)
    elif dataset_name == "afhq":
        dataset = get_afhq_v2(img_width, train, data_dir, **kwargs)
    elif dataset_name == "oxford_flowers":
        dataset = get_oxford_flowers102(img_width, train, data_dir, **kwargs)
    elif dataset_name == "mnist":
        dataset = get_dataset_mnist()
        sample_shape = (1, 32, 32)
    elif dataset_name == "fashion_mnist":
        dataset = get_dataset_fashion_mnist()
        sample_shape = (1, 32, 32)
    elif dataset_name == "emnist":
        dataset = get_emnist(**kwargs)
        sample_shape = (1, 32, 32)
    elif dataset_name == "svhn":
        dataset = get_svhn_dataset()
        sample_shape = (3, 32, 32)
    else:
        raise NotImplementedError(f"Invalid dataset name specified: {dataset_name}")

    if plot:
        if dataset_name in DATASETS_2D.keys():
            fig = plot_2d_samples(dataset)
        else:
            grid = torchvision.utils.make_grid(
                dataset[:100]["image"], nrow=10, padding=0
            )
            # [-1, 1] -> [0, 1] for plotting
            grid = (grid + 1.0) / 2.0
            # display the grid
            fig = plt.figure(figsize=(8, 8))
            plt.imshow(grid.permute(1, 2, 0).numpy())
            plt.axis("off")
            # Log to wandb only if it's initialized
        try:
            if wandb.run is not None:
                wandb.log({"dataset": wandb.Image(fig)}, step=0)
        except:
            # Skip logging if wandb is not available or initialized
            pass
            # plt.show()

    if dataset_name in DATASETS_2D.keys():
        return dataset, sample_shape

    if "num_samples" in kwargs:
        num_samples = kwargs["num_samples"] 
        indices = list(range(num_samples))
        dataset = torch.utils.data.Subset(dataset, indices)

    assert (
        "image" in dataset[0].keys() or "latent" in dataset[0].keys()
    ), "Dataset items must be dict with key `image` or `latent`. The dataset you're requesting apparently hasn't been brought into this format yet."

    # dataset, img_size = get_images_from_batch(dataset)
    try:
        sample_shape = dataset[0]["image"].shape
    except KeyError:
        sample_shape = dataset[0]["latent"].shape
    return dataset, sample_shape


def get_butterflies(res, train, data_dir, latent=False, augmented=False):

    if latent:
        assert train, "Latent dataset is only available for training"
        if augmented:
            data_path = os.path.join(data_dir, f"train_latents_{res}_augmented.pt")
        else:
            data_path = os.path.join(data_dir, f"train_latents_{res}.pt")
        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"Latent dataset not found at {data_path}. Please run the prepare_dataset.py first."
            )
        dataset = LatentDataset(data_path)
        return dataset

    if train:
        transform = transforms.Compose(
            [
                transforms.Resize((res, res)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )
    else:
        # Keep in [0, 1] and no augmentation for test set
        transform = transforms.Compose(
            [
                transforms.Resize((res, res)),
                transforms.ToTensor(),
            ]
        )

    dataset = ButterfliesDataset(
        root_dir=data_dir, train_split=train, transform=transform
    )

    return dataset


def get_afhq_v2(
    img_width, train, data_dir, subclass=None, latent=False, augmented=False
):
    if latent:
        assert train, "Latent dataset is only available for training"
        if augmented:
            data_path = os.path.join(data_dir, f"train_latents_{img_width}_augmented.pt")
        else:
            data_path = os.path.join(data_dir, f"train_latents_{img_width}.pt")
        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"Latent dataset not found at {data_path}. Please run the prepare_dataset.py first."
            )
        dataset = LatentDataset(data_path)

    if train:
        # Images in [-1, 1] + data augmentation
        transform = transforms.Compose(
            [
                transforms.Resize((img_width, img_width)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    else:
        # Keep in [0, 1] and no augmentation for test set
        transform = transforms.Compose(
            [
                transforms.Resize((img_width, img_width)),
                transforms.ToTensor(),
            ]
        )

    dataset = AFHQDataset(
        data_dir, transform=transform, train_split=train, class_name=subclass
    )
    return dataset


def get_oxford_flowers102(img_width, train, data_dir, latent=False, augmented=False):
    if latent:
        assert train, "Latent dataset is only available for training"
        if augmented:
            data_path = os.path.join(data_dir, f"train_latents_{img_width}_augmented.pt")
        else:
            data_path = os.path.join(data_dir, f"train_latents_{img_width}.pt")
        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"Latent dataset not found at {data_path}. Please run the prepare_dataset.py first."
            )
        dataset = LatentDataset(data_path)
        return dataset

    if train:
        # Images in [-1, 1] + data augmentation
        transform = transforms.Compose(
            [
                transforms.Resize((img_width, img_width)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
    else:
        # Keep in [0, 1] and no augmentation for test set
        transform = transforms.Compose(
            [
                transforms.Resize((img_width, img_width)),
                transforms.ToTensor(),
            ]
        )

    dataset = OxfordFlowersDataset(
        root_dir=data_dir, train_split=train, transform=transform
    )
    return dataset


def get_dataset_mnist():
    dataset = load_dataset("ylecun/mnist", split="train")
    preprocess = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )

    def transform(examples):
        images = [preprocess(image.convert("L")) for image in examples["image"]]
        return {"image": images}

    # apply transform to the entire dataset
    dataset = dataset.map(transform, batched=True)
    # make compatible with torch data loader
    dataset = dataset.with_format("torch", columns=["image"])

    return dataset


def get_dataset_fashion_mnist():
    dataset = load_dataset("fashion_mnist", split="train")
    preprocess = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )

    def transform(examples):
        images = [preprocess(image.convert("L")) for image in examples["image"]]
        return {"image": images}

    # apply transform to the entire dataset
    dataset = dataset.map(transform, batched=True)
    # make compatible with torch data loader
    dataset = dataset.with_format("torch", columns=["image"])

    return dataset


def get_svhn_dataset():
    """
    Load the SVHN dataset.
    """
    dataset = load_dataset("svhn", "cropped_digits", split="train")

    preprocess = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )

    def transform(examples):
        images = [preprocess(image.convert("RGB")) for image in examples["image"]]
        return {"image": images}

    # apply transform to the entire dataset
    dataset = dataset.map(transform, batched=True)
    # make compatible with torch data loader
    dataset = dataset.with_format("torch", columns=["image"])

    return dataset


def get_emnist(allowed_letters=("A", "B", "C")):
    """
    Load the EMNIST dataset (letters split), keep only selected letters, and output images as (1,32,32) normalized to [-1, 1].

    Params:
      allowed_letters: iterable of str letters to include (case-insensitive), e.g. ("A","B","C").
    """
    # Convert allowed_letters to set of lowercase strings
    allowed_letters = (
        {l.lower() for l in allowed_letters} if allowed_letters is not None else None
    )

    # Map letters to EMNIST label indices (EMNIST letters: 1-26 for A-Z)
    allowed_ids = (
        {ord(l) - ord("a") + 1 for l in allowed_letters}
        if allowed_letters is not None
        else None
    )

    # Load EMNIST dataset using torchvision
    transform = transforms.Compose(
        [
            transforms.Lambda(
                lambda img: transforms.functional.rotate(img, -90)
            ),  # Rotate -90 degrees
            transforms.Lambda(
                lambda img: transforms.functional.hflip(img)
            ),  # Horizontal flip
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),  # Normalize to [-1, 1]
        ]
    )

    full_dataset = torchvision.datasets.EMNIST(
        root="./data", split="letters", train=True, download=True, transform=transform
    )

    # Filter to keep only desired letters
    filtered_data = []
    filtered_labels = []

    for image, label in full_dataset:
        if allowed_ids is None or label in allowed_ids:
            filtered_data.append(image)
            filtered_labels.append(label)

    # Create a simple dataset class
    class FilteredEMNIST:
        def __init__(self, data, labels):
            self.data = data
            self.labels = labels

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            return {"image": self.data[idx], "label": self.labels[idx]}

    return FilteredEMNIST(filtered_data, filtered_labels)


def plot_2d_samples(samples, remove_outliers=True):
    fig = plt.figure()

    # use first 10000 samples (as during sampling)
    samples = samples[:10000]

    # remove outliers outside 3 std
    if remove_outliers:
        if isinstance(samples, np.ndarray):
            samples = torch.tensor(samples)
        std = torch.std(samples, dim=0)
        mean = samples.mean(dim=0)
        select = torch.abs(samples - mean) < 3 * std
        # logical and across dimension 1
        select = select.all(dim=1)
        samples = samples[select, :]
        samples = samples.detach().cpu().numpy()

    plt.scatter(samples[:, 0], samples[:, 1], c="r", alpha=0.25, s=5)
    plt.xlim(-4, 4)
    plt.axis("equal")
    return fig


def plot_2d_reconstructions(x_recon, x_gt):
    # 2 subplots, each dimension separately
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))

    # use first 10000 samples (as during sampling)
    x_recon = x_recon[:10000]
    x_gt = x_gt[:10000]

    # remove outliers outside 3 std. select the corresponding pairs of x_recon and x_gt
    if isinstance(x_recon, np.ndarray):
        x_recon = torch.tensor(x_recon)
        x_gt = torch.tensor(x_gt)
    std_recon = torch.std(x_recon, dim=0)
    mean_recon = x_recon.mean(dim=0)
    select = torch.abs(x_recon - mean_recon) < 3 * std_recon
    select = select.all(dim=1)
    x_recon = x_recon[select, :]
    x_gt = x_gt[select, :]
    x_recon = x_recon.detach().cpu().numpy()
    x_gt = x_gt.detach().cpu().numpy()

    # scatterplot separately for each dimension ("calibration plot")
    axs[0].scatter(x_gt[:, 0], x_recon[:, 0], c="b", alpha=0.25, s=5)
    axs[0].set_xlabel("Grond truth")
    axs[0].set_ylabel("Reconstruction")
    axs[0].set_title("Dimension 0: GT vs Recon")

    axs[1].scatter(x_gt[:, 1], x_recon[:, 1], c="g", alpha=0.25, s=5)
    axs[1].set_xlabel("Ground truth")
    axs[1].set_ylabel("Reconstruction")
    axs[1].set_title("Dimension 1: Ground truth vs Reconstruction")

    plt.tight_layout()

    return fig
