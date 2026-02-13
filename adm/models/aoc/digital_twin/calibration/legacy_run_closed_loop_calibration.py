import os
import math

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
import matplotlib.pyplot as plt
import numpy as np
import copy
import yaml
import itertools
from tqdm import tqdm
import pandas as pd


from torchdeq import get_deq

from models import AOCCell, FeedbackAOCModel
import torch.optim as optim
from typing import Dict, Optional, Callable
import time

from models.unit_cells.aoc_cell.calibration.trainer import ClosedLoopAOCTrainer
from models.unit_cells.aoc_cell.calibration.data import (
    DataGenerator,
    create_dataloader,
    create_oracle_model,
    add_oracle_targets,
    load_experimental_data,
    get_train_test_split,
)
from models.unit_cells.aoc_cell.calibration.plot import create_results_grid
from models.unit_cells.aoc_cell.calibration.tests import test_parallel_loop
from models.unit_cells.aoc_cell.calibration.eval import eval_test_loader
from omegaconf import DictConfig, OmegaConf
import copy
from models.unit_cells.aoc_cell.calibration.eval import eval_model_vs_target
from models.unit_cells.aoc_cell.calibration.plot import visualize_parameters


class ClosedLoopAOC(torch.nn.Module):
    """
    Implements a closed-loop AOC cell which adds closed-loop specific correction parameters to the standard AOC cell.
    Additionally implements fixed-point search function.


    TODO: This should become part of the AOC cell!
    """

    def __init__(self, cell_args, corr_alpha_scalar=False):
        super().__init__()
        self.aoc_dim = 48
        self.cell_args = cell_args
        self.corr_alpha_scalar = corr_alpha_scalar

        dim_corr_alpha = 1 if corr_alpha_scalar else self.aoc_dim

        # Scaling parameters
        self.closed_loop_correction = torch.nn.ParameterDict(
            {
                "corr_alpha": torch.nn.Parameter(torch.ones(1, dim_corr_alpha)),
                "corr_beta": torch.nn.Parameter(torch.ones(1, self.aoc_dim)),
                "corr_deq_inj": torch.nn.Parameter(torch.ones(1, self.aoc_dim)),
                "corr_offset": torch.nn.Parameter(torch.zeros(1, self.aoc_dim)),
                "corr_scale": torch.nn.Parameter(torch.zeros(1, self.aoc_dim)),
                "corr_fp_offset": torch.nn.Parameter(torch.zeros(1, self.aoc_dim)),
                "corr_fp_scale": torch.nn.Parameter(torch.ones(1, self.aoc_dim)),
            }
        )

        self.cell = self.init_cell(self.cell_args)

        # if hasattr(self.cell, "closed_loop_params"):
        #     print("Loading params from cell.")
        #     for p in self.closed_loop_correction:
        #         self.closed_loop_correction[p].data = self.cell.closed_loop_params[p].data.clone()

        self.batch_loop = torch.vmap(self.loop)
        self.deq = get_deq()

    def init_cell(self, cell_args):
        """
        Creates placeholder AOC cell for initialization. All inputs are passed into the forward only.
        """

        matrix_structure = FeedbackAOCModel.from_aoc_components(
            aoc_matrix=torch.empty((self.aoc_dim, self.aoc_dim), device="cuda"),
            aoc_bias=torch.zeros((self.aoc_dim,), device="cuda"),
            apply_tanh_to_layer=[True],
            layer_shapes=[(48, 48)],
        )

        cell_args["matrix_structure"] = matrix_structure
        cell = AOCCell(**cell_args).to("cuda")

        for param in cell.parameters():
            param.requires_grad = False  # Disable gradients for the cell parameters
        return cell

    def loop(self, z, alpha, beta, matrix, bias, train_dt=True):
        """
        Performs a single step of the closed-loop AOC cell for a single sample.
        :param z: Input tensor.
        :param x: Bias vector.
        :param alpha: Alpha parameter for the AOC cell.
        :param beta: Beta parameter for the AOC cell.
        :param matrix: Weight matrix of the AOC cell.
        """

        bias_corr = (
            bias.reshape(1, self.aoc_dim) * self.closed_loop_correction["corr_deq_inj"]
            + self.closed_loop_correction["corr_offset"]
            + self.closed_loop_correction["corr_scale"] * beta.reshape(1, self.aoc_dim)
        )
        alpha_corr = (
            alpha.reshape(1, self.aoc_dim) * self.closed_loop_correction["corr_alpha"]
        )
        beta_corr = (
            beta.reshape(1, self.aoc_dim) * self.closed_loop_correction["corr_beta"]
        )

        # Get the cell with the corrected parameters
        return self.cell(
            z.reshape(1, self.aoc_dim),
            x=bias_corr,
            alpha=alpha_corr,
            beta=beta_corr,
            matrix=matrix,
            train_dt=train_dt,  # Always train in DT mode
        ).squeeze(0)

    def forward(self, alpha, beta, matrix, bias, train_dt=True):

        def forward_fn(z):
            return self.batch_loop(z, alpha, beta, matrix, bias, train_dt=train_dt)

        fp, stats = self.deq(forward_fn, bias)
        fp = fp[-1]
        # Apply corrections to the fixed point
        fp = fp * self.closed_loop_correction["corr_fp_scale"] + self.closed_loop_correction["corr_fp_offset"]
        return fp

    def export_calibrated_config(self, config_file, output_file=None):
        """
        Exports the configuration of the AOC cell to a YAML file.
        """

        closed_loop_correction = {
            key: value.squeeze().tolist()
            for key, value in self.closed_loop_correction.items()
        }

        with open(config_file, "r") as f:
            config = yaml.safe_load(f)

        config["closed_loop_correction"] = closed_loop_correction
        if output_file is None:
            output_file = config_file.split(".yaml")[0] + "_closed.yaml"

        os.makedirs(os.path.split(output_file)[0], exist_ok=True)
        with open(output_file, "w") as f:
            yaml.dump(config, f, default_flow_style=False)
        print(f"Configuration exported to {output_file}")


# Example usage in your main function:
if __name__ == "__main__":

    cell_args = {
        "normalise_matrix": True,
        "init_scale": 1.0,
        "apply_weight_distortion": True,
        "apply_input_efficiencies": True,
        "apply_output_efficiencies": False,
        "apply_pbs_crosstalk": False,
        "apply_pd_crosstalk": True,
        "apply_slm_darkness": False,
        "compensate_weight_distortion": False,
        "hardware_parameters": "models/unit_cells/aoc_cell/configs/August_2025_closed_a059.yaml",
    }

    config = {
        "seed": 45,
        "base_dir": "closed-loop-fit",
        "experimental_data": "seed_45_1000_setting2_n_alphas_1_lab_oa",
        "test_size": 0.1,
        "trainer": {
            "lr": 1e-3,
            "batch_size": 100,
            "num_epochs": 50,
        },
        "data": {
            "num_train": 1000,
            "num_alphas": 1,
            "corr_alpha_scalar": True,
            "setting": 2,  # Setting 2 is a059, setting 1 is a08
        },
    }
    config = OmegaConf.create(config)

    train = False
    generate_data = False

    if generate_data:
        torch.manual_seed(config.seed + 2)  # Different seed for student
        data_gen = DataGenerator(
            aoc_dim=48,
            setting=config.data.setting,
            num_alphas=config.data.num_alphas,
        )
        data_gen.save_dataset(
            num_train=config["data"]["num_train"], num_val=2000, num_test=2000, seed=config.seed
        )

    data_path = os.path.join(config.base_dir, f"data/{config.experimental_data}.npz")
    data = load_experimental_data(data_path, config.test_size, config.seed)
    data = get_train_test_split(
        data["train"], test_size=config.test_size, seed=config.seed
    )  # Only `train` entry is filled

    model = ClosedLoopAOC(cell_args, corr_alpha_scalar=config.data.corr_alpha_scalar)
    model = model.to("cuda")

    save_dir = os.path.join(config.base_dir, f"checkpoints/{config.experimental_data}")
    trainer = ClosedLoopAOCTrainer(
        model=model,
        config=config.trainer,
        train_data=data["train"],
        val_data=data["test"],
        device="cuda",
        log_interval=50,
        save_dir=save_dir,
    )

    # Train the model to match oracle targets
    if train and config.trainer.num_epochs > 0:
        trainer.train(
            num_epochs=config.trainer.num_epochs, save_best=True, save_every=5
        )

    # Optional: Load best model and evaluate
    trainer.load_checkpoint(f"{save_dir}/best_model.pt")

    config_path = os.path.join(
        config.base_dir,
        f"results/{config.experimental_data}/{config.experimental_data}_config.yaml",
    )
    model.export_calibrated_config(
        cell_args["hardware_parameters"],
        output_file=config_path,
    )

    # --------------- Evaluation ----------------------
    new_cell_args = copy.deepcopy(cell_args)
    new_cell_args["hardware_parameters"] = config_path

    # Create a new model with the updated hardware parameters
    model_new = ClosedLoopAOC(
        new_cell_args, corr_alpha_scalar=config.data.corr_alpha_scalar
    ).to("cuda")

    result_dir = os.path.join(config.base_dir, f"results/{config.experimental_data}")
    os.makedirs(result_dir, exist_ok=True)

    all_model_outputs, all_targets, total_samples, total_mse = eval_test_loader(
        data["test"], model, save_dir=result_dir
    )

    all_model_outputs_new, all_targets, total_samples, total_mse = eval_test_loader(
        data["test"], model_new, save_dir=result_dir, train_dt=False
    )

    # FP correction applied manually
    scale = model_new.cell.closed_loop_params.corr_fp_scale.to(
        all_model_outputs_new.device
    )
    offset = (
        model_new.cell.closed_loop_params.corr_fp_offset.to(
            all_model_outputs_new.device
        )
    )
    all_model_outputs_new = all_model_outputs_new * scale + offset

    eval_model_vs_target(
        all_model_outputs,
        all_targets,
        result_file=os.path.join(result_dir, "dt_vs_experiment.png"),
    )
    eval_model_vs_target(
        all_model_outputs_new,
        all_targets,
        result_file=os.path.join(result_dir, "new_dt_vs_experiment.png"),
    )

    visualize_parameters(
        model, result_file=os.path.join(result_dir, "model_parameters.png")
    )
    print("Evaluation complete.")
