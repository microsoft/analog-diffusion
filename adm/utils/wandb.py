"""
Copied from https://github.com/health-futures/fmps/blob/main/fmps/utils/wandb.py

Modified afterwards.
Note that everything that gets saved into the wandb.run.dir is automatically saved to the wandb server.
So to make it clean don't use wandb save and instead just save everything into the `save_dir`, which
when not specified defaults to `wandb.run.dir`.
"""

import os
import torch
import wandb
import glob
from typing import Union
import re


def restore_state(
    wandb_project,
    wandb_entity,
    wandb_run_id,
    restore_step: Union[int, str, None],
    model=None,
    ema_model=None,
    optimizer=None,
    lr_scheduler=None,
    model_save_dir=None,
):
    if model_save_dir:
        print(f"Restoring model from local directory {model_save_dir}.")

        if restore_step is None or restore_step == -1 or restore_step == "latest":
            restore_step = find_latest_checkpoint(wandb_run_id, model_save_dir)

        model_path = os.path.join(
            model_save_dir, wandb_run_id, f"model/step_{restore_step}.pt"
        )
        checkpoint_dict = torch.load(model_path, map_location="cpu", weights_only=False)
    else:
        print("Restoring model from wandb.")

        if restore_step is None or restore_step == -1 or restore_step == "latest":
            raise NotImplementedError(
                "Auto-finding latest checkpoint from wandb not implemented. Please specify restore_step."
            )

        run_path = os.path.join(wandb_entity, wandb_project, wandb_run_id)
        best_model = wandb.restore(f"model/step_{restore_step}.pt", run_path=run_path)
        checkpoint_dict = torch.load(
            best_model.name, map_location="cpu", weights_only=False
        )

    if model is not None:
        model.load_state_dict(checkpoint_dict["model"])
    if ema_model is not None:
        ema_model.load_state_dict(checkpoint_dict["ema_model"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint_dict["optimizer"])
    if lr_scheduler is not None:
        lr_scheduler.load_state_dict(checkpoint_dict["lr_scheduler"])
    global_step = checkpoint_dict["step"]
    return global_step, model, ema_model, optimizer, lr_scheduler


def find_latest_checkpoint(wandb_run_id, model_save_dir):
    # Find all checkpoint files and get the latest one
    checkpoint_dir = os.path.join(model_save_dir, wandb_run_id, "model")
    checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "step_*.pt"))

    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoint files found in {checkpoint_dir}")

    # Extract step numbers and find the maximum
    step_numbers = []
    for file in checkpoint_files:
        filename = os.path.basename(file)
        step_str = filename.replace("step_", "").replace(".pt", "")
        try:
            step_numbers.append(int(step_str))
        except ValueError:
            continue

    if not step_numbers:
        raise ValueError("No valid checkpoint files found")

    restore_step = max(step_numbers)
    print(f"Found latest checkpoint at step {restore_step}")
    return restore_step


def restore_wandb_files(run_id, team_name, project_name):
    """
    Restore files from a specific wandb run.
    Only used to restore VAE for latent experiments, but can be used more generally if needed.

    :param run_id: The ID of the wandb run.
    :param team_name: The name of the wandb team.
    :param project_name: The name of the wandb project.
    """
    run_path = f"{team_name}/{project_name}/{run_id}"
    wandb.restore("diffusion_pytorch_model.bin", run_path=run_path)
    wandb.restore("config.json", run_path=run_path)
    wandb.restore("vae.yaml", run_path=run_path)
