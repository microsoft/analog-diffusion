#!/usr/bin/env python3
"""
Main script to prepare datasets for training.
Calls individual dataset preparation scripts based on --dataset argument.
"""

import argparse
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Prepare datasets for training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["afhq", "butterflies", "flowers"],
        help="Dataset to prepare: afhq, butterflies, or flowers (oxford)",
    )

    # Common arguments for all datasets
    parser.add_argument(
        "--encode_latents",
        action="store_true",
        help="Encode images to latents using VAE",
    )
    parser.add_argument(
        "--res",
        type=int,
        default=256,
        help="Image resolution",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Dataset directory (for download). If not specified, uses dataset-specific default",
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
        default=None,
        help="Batch size for encoding. If not specified, uses dataset-specific default",
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=None,
        help="Train/test split ratio. If not specified, uses dataset-specific default",
    )
    parser.add_argument(
        "--include_flips",
        action="store_true",
        default=False,
        help="Include horizontal flip augmentation",
    )

    # Oxford Flowers specific arguments
    parser.add_argument(
        "--source",
        type=str,
        default="torchvision",
        choices=["torchvision", "huggingface"],
        help="Download source for Oxford Flowers: torchvision or huggingface",
    )

    args = parser.parse_args()

    # Map dataset names to module paths
    modules = {
        "afhq": "adm.utils.data_utils.prepare_afhq",
        "butterflies": "adm.utils.data_utils.prepare_butterflies",
        "flowers": "adm.utils.data_utils.prepare_oxford_flowers",
    }

    module_name = modules[args.dataset]

    # Build command to call the individual script as a module
    cmd = [sys.executable, "-m", module_name]

    # Add common arguments
    if args.encode_latents:
        cmd.append("--encode_latents")

    cmd.extend(["--res", str(args.res)])

    if args.data_dir is not None:
        cmd.extend(["--data_dir", args.data_dir])

    if args.data_root is not None:
        cmd.extend(["--data_root", args.data_root])

    if args.batch_size is not None:
        cmd.extend(["--batch_size", str(args.batch_size)])

    if args.train_ratio is not None:
        cmd.extend(["--train_ratio", str(args.train_ratio)])

    if args.include_flips:
        cmd.append("--include_flips")

    # Add dataset-specific arguments
    if args.dataset == "flowers":
        cmd.extend(["--source", args.source])

    # Print the command for transparency
    print(f"Running: {' '.join(cmd)}")
    print("-" * 80)

    # Call the individual script
    result = subprocess.run(cmd)

    # Exit with the same code as the subprocess
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
