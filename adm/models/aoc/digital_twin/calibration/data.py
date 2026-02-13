from pyparsing import Optional
import torch
import numpy as np
import os
import yaml
import itertools
from typing import Optional, Tuple

from torch.utils.data import Dataset, DataLoader
from adm.utils.model_utils import build_sequential_model
from models import FeedbackAOCModel
from adm.utils.run_utils import (
    make_deterministic,
)
from sklearn.model_selection import train_test_split


class DictTensorDataset(Dataset):
    """
    Dataset for dictionary of tensors/arrays with the same first dimension (batch size).
    """

    def __init__(self, data_dict, device="cpu"):
        """
        Args:
            data_dict: Dictionary where values are tensors/arrays with same first dimension
            device: Device to move tensors to
        """
        self.data_dict = {}
        self.device = device

        # Convert all arrays to tensors and move to device
        for key, value in data_dict.items():
            if isinstance(value, torch.Tensor):
                self.data_dict[key] = value.to(device)
            else:
                self.data_dict[key] = torch.from_numpy(value).to(device)

        # Get the length from the first tensor
        self.length = len(next(iter(self.data_dict.values())))

        # Verify all tensors have the same first dimension
        for key, tensor in self.data_dict.items():
            if len(tensor) != self.length:
                raise ValueError(
                    f"All tensors must have the same first dimension. "
                    f"Got {len(tensor)} for key '{key}', expected {self.length}"
                )

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        """Return a dictionary with the same keys but only the idx-th sample"""
        return {key: tensor[idx] for key, tensor in self.data_dict.items()}


def create_dataloader(data_dict, batch_size=32, shuffle=True, device="cpu", **kwargs):
    """
    Create a DataLoader from a dictionary of tensors.

    Args:
        data_dict: Dictionary of tensors/arrays
        batch_size: Batch size for the dataloader
        shuffle: Whether to shuffle the data
        device: Device to move data to
        **kwargs: Additional arguments for DataLoader

    Returns:
        DataLoader instance
    """
    dataset = DictTensorDataset(data_dict, device=device)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, **kwargs)


class DataGenerator:
    """
    Generates random data for testing the closed-loop AOC cell.
    """

    def __init__(
        self,
        model_config: str = "4layer_alternative",
        matrix_mask: Optional[torch.Tensor] = None,
        num_alphas: Optional[int] = None,
        alpha_range: Optional[Tuple] = None,
        beta_range: Optional[Tuple] = None,
        bias_range: Optional[Tuple] = None,
        setting: Optional[int] = None,
        save_path: Optional[str] = None,
        **kwargs,
    ):
        """
        Args:
            model_config: Configuration for the model architecture (hydra style config file)
            matrix_mask: Mask for the AOC matrix (alternative to model_config)
            num_alphas: Number of different alpha values to generate
            alpha_range: Range of alpha values
            beta_range: Range of beta values
            bias_range: Range of bias values
            setting: Setting for the data generation (contains set of ranges for alpha, beta, bias)
        """
        if matrix_mask is not None:
            assert (
                model_config is None
            ), "Cannot specify both model_config and matrix_mask"

        if setting == 1:
            assert (
                alpha_range is None and beta_range is None and bias_range is None
            ), "Cannot specify both setting and ranges"
            self.alpha_range = (0.7, 0.84)
            self.beta_range = (20, 28)
            self.bias_range = (-0.2, 0.2)
        elif setting == 2:
            assert (
                alpha_range is None and beta_range is None and bias_range is None
            ), "Cannot specify both setting and ranges"
            self.alpha_range = (0.5, 0.65)
            self.beta_range = (20, 70)
            self.bias_range = (-0.4, 0.4)
        else:
            assert setting is None, "Setting must be 1, 2 or None"
            self.alpha_range = alpha_range
            self.beta_range = beta_range
            self.bias_range = bias_range

        self.mask = self._get_current_model_mask(model_config)
        self.aoc_dim = self.mask.shape[0]
        self.setting = setting
        self.num_alphas = num_alphas
        self.save_path = save_path

    def _get_current_model_mask(self, model_config):
        matrix_structure = yaml.safe_load(
            open(f"configs/aocflow/matrix_structure/{model_config}.yaml")
        )

        torch_model = build_sequential_model(matrix_structure["architecture"])

        # Compute the corresponding SLM layout
        if isinstance(matrix_structure["layer_order"], int):
            matrix_model = FeedbackAOCModel.from_torch_model(torch_model)
            slm_layout = list(itertools.permutations(range(len(matrix_model.weights))))[
                matrix_structure["layer_order"]
            ]
        else:
            slm_layout = matrix_structure["layer_order"]

        matrix_structure = FeedbackAOCModel.from_torch_model(
            torch_model, layer_order=slm_layout
        )

        mask = (matrix_structure.build_aoc_matrix() != 0).float()
        return mask

    def generate_data(self, num_samples):
        # Setting 1: alpha in [0.7, 0.84], beta in [20, 28], bias in [-0.2, 0.2]
        # Setting 2: alpha in [0.5, 0.65], beta in [60, 70], bias in [-0.4, 0.4]

        if self.num_alphas is None:
            alpha = (
                self.alpha_range[0]
                + (self.alpha_range[1] - self.alpha_range[0])
                * torch.rand((num_samples, self.aoc_dim))
            ).numpy()
        else:
            alphas = []
            if num_samples % self.num_alphas != 0:
                repeat = num_samples // (self.num_alphas - 1)
            else:
                repeat = num_samples // self.num_alphas
            for i in range(self.num_alphas):
                alpha = self.alpha_range[0] + (
                    self.alpha_range[1] - self.alpha_range[0]
                ) * torch.rand((1, self.aoc_dim))
                alphas.append(alpha.repeat(repeat, 1))
            alpha = torch.cat(alphas, axis=0).numpy()[:num_samples]

        beta = (
            self.beta_range[0]
            + (self.beta_range[1] - self.beta_range[0])
            * torch.rand((num_samples, self.aoc_dim))
        ).numpy()

        # Sample bias from Gaussian with std=range/2 and clip to [-range, range]
        bias = (
            torch.randn((num_samples, self.aoc_dim)).numpy() * self.bias_range[1] / 2
        ).clip(self.bias_range[0], self.bias_range[1])

        matrix = torch.randn((num_samples, self.aoc_dim, self.aoc_dim)) * self.mask
        matrix = matrix / matrix.reshape(num_samples, -1).abs().max(-1).values.reshape(
            num_samples, 1, 1
        )  # Normalize the matrix
        matrix = matrix.numpy()
        return {"alpha": alpha, "beta": beta, "matrix": matrix, "bias": bias}

    def save_dataset(self, num_train, num_val, num_test, seed=42):
        """
        Generates and saves a dataset of random data for training, validation, and testing.
        """
        print("Generating training data.")
        make_deterministic(seed)
        train_data = self.generate_data(num_train)
        val_data = self.generate_data(num_val)
        test_data = self.generate_data(num_test)

        dataset = {
            "train": train_data,
            "val": val_data,
            "test": test_data,
        }

        if self.save_path is None:
            filename = os.path.join(
                "closed-loop-fit",
                "data",
                f"seed_{seed}_{num_train}_setting{self.setting}_n_alphas_{self.num_alphas}.npz",
            )
        else:
            filename = self.save_path

        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "wb") as f:
            np.savez_compressed(f, dataset)
        print(f"Dataset saved to {filename}")
        return dataset


def get_train_test_split(data, test_size, seed):
    n_samples = len(next(iter(data.values())))
    indices = np.arange(n_samples)
    train_indices, test_indices = train_test_split(
        indices, test_size=test_size, random_state=seed
    )

    # Create train and test dictionaries
    train_data = {}
    test_data = {}
    for key in ["alpha", "beta", "matrix", "bias", "targets"]:
        if key not in data:
            raise KeyError(f"Key '{key}' not found in the dataset.")

        values = data[key]
        train_data[key] = values[train_indices].astype(np.float32)
        test_data[key] = values[test_indices].astype(np.float32)
    return {"train": train_data, "test": test_data}


def load_experimental_data(data_path, test_size, seed):
    print(f"Using experimental data from {data_path}")
    data = np.load(data_path, allow_pickle=True)["arr_0"].item()
    data["train"]["targets"] = data["train"]["lab_fp"]
    return data


################## Synthetic data ###########################


def create_oracle_model(
    model_class, cell_args, spread=0.2, random_seed=123, corr_alpha_scalar=False
):
    """
    Create an oracle model with random but known ground truth parameters.
    """
    torch.manual_seed(random_seed)
    oracle = model_class(cell_args, corr_alpha_scalar=corr_alpha_scalar).to("cuda")

    scaling_shift = 1 - spread / 2

    # Set some non-trivial ground truth parameters
    with torch.no_grad():
        oracle.corr_alpha.data = (
            torch.rand_like(oracle.corr_alpha) * spread + scaling_shift
        )  # [0.75, 1.25]
        oracle.corr_beta.data = (
            torch.rand_like(oracle.corr_beta) * spread + scaling_shift
        )  # [0.75, 1.25]
        oracle.corr_deq_inj.data = (
            torch.rand_like(oracle.corr_deq_inj) * spread + scaling_shift
        )  # [0.75, 1.25]
        oracle.corr_fp_offset.data = (
            torch.rand_like(oracle.corr_fp_offset) * spread - spread / 2
        )  # [-0.25, 0.25]
        oracle.corr_fp_scale.data = (
            torch.rand_like(oracle.corr_fp_scale) * spread + scaling_shift
        )  # [0.75, 1.25]
        oracle.corr_offset.data = (
            torch.rand_like(oracle.corr_offset) * spread - spread / 2
        )  # [-0.25, 0.25]
        oracle.corr_scale.data = (
            torch.rand_like(oracle.corr_scale) * spread / 70.0 - spread / 2 / 70.0
        )  # [0.75, 1.25]

    # Freeze oracle parameters
    for param in oracle.parameters():
        param.requires_grad = False

    print("Created oracle model.")
    # print("Oracle model created with ground truth parameters:")
    # for name, param in oracle.named_parameters():
    #     if "corr_" in name:
    #         print(f"  {name}: {param.flatten()[:5].tolist()}... (shape: {param.shape})")

    return oracle


def add_oracle_targets(data_dict, oracle_model, noise_std=0.0, device="cuda"):
    """
    Add oracle-computed targets to the dataset.

    Args:
        data_dict: Dictionary containing train/val/test splits
        oracle_model: The oracle model to compute targets
        device: Device to run computations on

    Returns:
        Modified data_dict with 'targets' added to each split
    """
    oracle_model.eval()

    for split_name in ["train", "val", "test"]:
        if split_name not in data_dict:
            continue

        split_data = data_dict[split_name]

        # Convert to tensors and move to device
        alpha = torch.from_numpy(split_data["alpha"]).to(device)
        beta = torch.from_numpy(split_data["beta"]).to(device)
        matrix = torch.from_numpy(split_data["matrix"]).to(device)
        bias = torch.from_numpy(split_data["bias"]).to(device)

        print(
            f"Computing oracle targets for {split_name} split ({len(alpha)} samples)..."
        )

        # Compute targets in batches to avoid memory issues
        batch_size = 1000
        targets = []
        valid_indices = []  # Track which samples are valid (no NaNs)

        with torch.no_grad():
            for i in tqdm(
                range(0, len(alpha), batch_size), desc=f"Oracle {split_name}"
            ):
                end_idx = min(i + batch_size, len(alpha))

                batch_alpha = alpha[i:end_idx]
                batch_beta = beta[i:end_idx]
                batch_matrix = matrix[i:end_idx]
                batch_bias = bias[i:end_idx]

                # Compute oracle targets
                batch_targets = (
                    oracle_model(batch_alpha, batch_beta, batch_matrix, batch_bias)
                    + torch.randn_like(batch_bias) * noise_std
                )

                # Check for NaN values and filter them out
                nan_mask = torch.isnan(batch_targets).any(dim=1)  # Check each sample
                valid_mask = ~nan_mask  # Invert to get valid samples

                if nan_mask.any():
                    num_nans = nan_mask.sum().item()
                    print(
                        f"Warning: Found {num_nans} samples with NaNs in batch {i//batch_size}, removing them"
                    )

                # Only keep valid samples (no NaNs)
                if valid_mask.any():
                    valid_targets = batch_targets[valid_mask]
                    targets.append(valid_targets.cpu())

                    # Track the global indices of valid samples
                    batch_indices = torch.arange(i, end_idx, device=device)[valid_mask]
                    valid_indices.extend(batch_indices.cpu().tolist())

        if not targets:
            raise ValueError(f"All samples in {split_name} split contain NaNs!")

        # Concatenate all valid targets
        all_targets = torch.cat(targets, dim=0).numpy()

        # Convert valid_indices to numpy array for indexing
        valid_indices = np.array(valid_indices)

        # Filter all data arrays to only include valid samples
        filtered_data = {}
        original_size = len(split_data["alpha"])

        for key, value in split_data.items():
            if isinstance(value, torch.Tensor):
                # For tensors, convert to numpy first
                filtered_data[key] = value.cpu().numpy()[valid_indices]
            else:
                # For numpy arrays
                filtered_data[key] = value[valid_indices]

        # Add the targets
        filtered_data["targets"] = all_targets

        # Update the split data
        data_dict[split_name] = filtered_data

        print(
            f"Filtered {split_name}: {original_size} -> {len(valid_indices)} samples "
            f"(removed {original_size - len(valid_indices)} samples with NaNs)"
        )
        print(f"Added targets to {split_name}: shape {all_targets.shape}")

    return data_dict
