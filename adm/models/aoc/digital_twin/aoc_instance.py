"""
Module concerned with defining and exporting to the AOC instance format.
"""

import os
import json
from dataclasses import dataclass, asdict, field
import random
import string
from typing import Any, Dict, List, Optional, Tuple, Union
import yaml  # type: ignore
import numpy as np
import torch
import shutil
import matplotlib.pyplot as plt
import wandb
from torch import nn
from tqdm import tqdm

from adm.models.aoc.digital_twin_model import DigitalTwin

from adm.pipelines.pipeline_aocflow import AOCFlowPipeline as Pipeline
from adm.utils.eval import plot_samples_and_convergence


from adm.models.aoc.digital_twin_model import (
    LatentDigitalTwinWeightTied,
)
from adm.utils.utils import stack_dict_list
from adm.models.aoc.digital_twin.aoc_cell import QuantizeFunction


LATEST_AOC_VERSION = "5.0.0"


@dataclass
class MLInstanceSpec:
    """
    ML-specific fields for AOC instance.
    """

    deq_input: np.ndarray
    initial_condition: Optional[np.ndarray]
    target: np.ndarray
    alpha_0: Optional[float]
    alpha_1: Optional[float]
    beta: float
    gamma_0: Optional[float]
    gamma_1: Optional[float]
    function_input: Optional[np.ndarray]
    additional_info: Dict[str, Any]
    gain_1: float = 1.0
    gain_2: float = 1.0
    n_ens: Optional[int] = None
    n_ens_iter: Optional[int] = None
    # ImplicitFlow specific
    in_scaling: Optional[torch.Tensor] = None
    out_scaling: Optional[torch.Tensor] = None
    time_embedding: Optional[torch.Tensor] = None
    num_inference_steps: Optional[int] = None
    input_indices: Optional[List[int]] = None
    output_indices: Optional[List[int]] = None
    diffusion_step: Optional[int] = None
    bias: Optional[torch.Tensor] = None
    fp_correction_scale: Optional[torch.Tensor] = None
    fp_correction_offset: Optional[torch.Tensor] = None
    alpha_correction: Optional[torch.Tensor] = None


@dataclass
class AOCInstance:
    """
    Type spec for AOC instance files.

    The JSON this class is based on should satisfy the schema here:
    https://msr-optics.visualstudio.com/OpticalCompute/_git/AIM-Lab?
    File Path:
        /aim/common/instance_spec.py
    """

    interactions: np.ndarray
    problem_type: str
    bit_depth: int
    name: str
    model: str
    solutions: np.ndarray
    ml_spec: MLInstanceSpec
    version: str = LATEST_AOC_VERSION
    # AOC-specific fields - these are defaulted
    solution_obj: Optional[str] = None
    solution_obj_trivial: Optional[str] = None
    is_trivial: bool = False
    num_attempts_to_get_nontrivial_instance: int = 0
    binary_vars: List[int] = field(default_factory=list)
    objective_constant_ising: float = 0.0
    only_negative: bool = False


def write_info_file_flow(
    export_folder: str,
    num_inference_steps: int,
    model: DigitalTwin,
):
    """
    Write a file containing information about the experiment.
    """
    alpha = (
        model.unit_cell_.alpha.detach().cpu().squeeze().numpy().tolist()
        if model.unit_cell_.alpha is not None
        else 0.0
    )
    beta = model.unit_cell_.beta.detach().cpu().squeeze().numpy().tolist()

    info_file = os.path.join(export_folder, "deq_experiment_info.yaml")
    info_dict = {
        "export_folder": export_folder,
        "num_inference_steps": num_inference_steps,
        "output_indices": model.unit_cell_.matrix_structure.output_positions.tolist(),
        "beta": beta,
        "alpha": alpha,
    }
    with open(info_file, "w", encoding="UTF-8") as handle:
        yaml.dump(info_dict, handle)


def export_aoc_flow_instances_lean(
    model, bitwidth, exp_tensors, n_max_instances, export_folder, train_dataset=None
):
    # Save config
    os.makedirs(os.path.join(export_folder, "digital_twin"), exist_ok=True)
    config = wandb.config.model["unit_cell"]["args"]["hardware_parameters"]
    config_name = os.path.split(config)[1]
    default_config_dir = os.path.join(os.path.dirname(__file__), "configs")
    shutil.copy(
        os.path.join(default_config_dir, config_name),
        os.path.join(export_folder, "digital_twin", config_name),
    )

    # Save DT args
    with open(
        os.path.join(export_folder, "digital_twin", "training_cell_args.json"), "w"
    ) as f:
        json.dump(wandb.config.model["unit_cell"]["args"], f, indent=4)

    # Save tensors
    # The noise to initiate the diffusion process
    np.save(
        os.path.join(export_folder, "initial_noise.npy"),
        exp_tensors["input"][:n_max_instances, 0],
    )

    # Ground truth tensors to compare experiment (not to be used for eval)
    os.makedirs(os.path.join(export_folder, "gt_tensors"), exist_ok=True)
    np.save(
        os.path.join(export_folder, "gt_tensors", "deq_inputs.npy"),
        exp_tensors["deq_inj_total"][:n_max_instances],
    )
    np.save(
        os.path.join(export_folder, "gt_tensors", "fixed_points.npy"),
        exp_tensors["fixed_point"][:n_max_instances],
    )
    np.save(
        os.path.join(export_folder, "gt_tensors", "solutions.npy"),
        exp_tensors["output"][:n_max_instances],
    )

    # Save some training data
    train_dataset = (
        train_dataset["image"][:1000]
        if hasattr(train_dataset, "features")
        else train_dataset
    )
    np.save(
        os.path.join(export_folder, "gt_tensors", "train_dataset.npy"),
        train_dataset.cpu().numpy(),
    )

    write_info_file_flow(
        export_folder=export_folder,
        num_inference_steps=model.config.num_inference_steps,
        model=model,
    )

    quantized_matrix, scale, _ = QuantizeFunction.quantize(
        model.unit_cell_.matrix.detach().cpu(),
        n_bit=bitwidth,
        move_zero_point=False,
    )

    if model.unit_cell_.new_closed_loop_correction:
        fp_correction_scale = (
            model.unit_cell_.closed_loop_params.corr_fp_scale.squeeze().tolist()
        )
        fp_correction_offset = (
            model.unit_cell_.closed_loop_params.corr_fp_offset.squeeze().tolist()
        )
        alpha_correction = (
            model.unit_cell_.closed_loop_params.corr_alpha.squeeze().tolist()
        )
    else:
        fp_correction_scale = 1.0
        fp_correction_offset = 0.0
        alpha_correction = 1.0

    aoc_instance = AOCInstance(
        interactions=quantized_matrix.numpy(),
        problem_type="MACHINELEARNING",
        solutions=None,
        ml_spec=MLInstanceSpec(
            deq_input=None,
            initial_condition=None,
            target=None,
            alpha_0=model.unit_cell_.alpha.tolist(),
            alpha_1=model.unit_cell_.alpha.tolist(),
            beta=model.unit_cell_.beta.tolist(),
            gamma_0=None,
            gamma_1=None,
            function_input=None,
            additional_info=None,
            n_ens=None,
            n_ens_iter=None,
            # ImplicitFlow specific
            in_scaling=model.in_scaling.item(),
            out_scaling=model.out_scaling.item(),
            time_embedding=model.time_embedding_.squeeze().tolist(),
            num_inference_steps=model.config.num_inference_steps,
            input_indices=model.unit_cell_.matrix_structure.input_positions,
            output_indices=model.unit_cell_.matrix_structure.output_positions,  # [int(output_indices[0]), int(output_indices[1] - 1)],
            diffusion_step=None,
            bias=model.unit_cell_.bias.tolist(),
            fp_correction_scale=fp_correction_scale,
            fp_correction_offset=fp_correction_offset,
            alpha_correction=alpha_correction,
        ),
        bit_depth=bitwidth,
        model=str(type(model)),
        name="Diffusion",
    )
    file_path = os.path.join(export_folder, "aoc_instance.json")
    with open(file_path, "w", encoding="utf-8") as handle:
        json.dump(asdict(aoc_instance), handle, default=tensor_to_list)
    # write_aoc_json_file(asdict(aoc_instance), file_path)

    # Save output processing model (only for latent DMs)
    if type(model) == LatentDigitalTwinWeightTied:
        output_model_path = os.path.join(export_folder, "output_processing_model.pth")
        torch.save(model.vae.decoder, output_model_path)


def sample_aoc_flow_instances(
    model,
    noise_scheduler,
    n_max_instances,
    seed=1,
    wandb_section="export",
    save_path=None,
):
    # if not isinstance(model, LatentDigitalTwinWeightTied):
    model.eval()
    pipeline = Pipeline(
        unet=model,
        scheduler=noise_scheduler,
    ).to(model.device)

    samples = pipeline(
        batch_size=max(n_max_instances, 3000),  # all samples with one batch
        generator=torch.manual_seed(seed),
        return_dict=True,
        return_intermediate=True,
    ).images
    samples_dict_list = pipeline.logs["solver_stats"]
    # deq_inj_0 = pipeline.logs["solver_stats"][0]["input"] + model.unit_cell_.bias

    if save_path is not None:
        os.makedirs(os.path.join(save_path, "convergence"), exist_ok=True)
        for step, stats in enumerate(pipeline.logs["solver_stats"]):
            traces = torch.from_numpy(np.asarray(stats["ind_trace"]))
            s, n, d = traces.shape
            fig, axes = plt.subplots(4, 12, figsize=(5 * 12, 4 * 4), sharex=True)
            axes = (
                axes.flatten() if d > 1 else [axes]
            )  # Flatten axes for single dimension
            if d == 1:
                axes = [axes]  # Ensure axes is iterable

            for dim in range(d):
                ax = axes[dim]
                for curve in range(n):
                    ax.plot(np.arange(s), traces[:, curve, dim], alpha=0.5)
                ax.set_title(f"Dimension {dim}")
                ax.set_xlabel("iters")
                ax.set_yscale("log")
                ax.set_ylabel(r"$|x_t - x_{t-1}|$")

            fig.suptitle(f"Convergence Traces at Step {step}", fontsize=16)
            plt.tight_layout()
            plt.savefig(
                os.path.join(save_path, "convergence", f"diffusion_step_{step}.png")
            )
            plt.close(fig)

    plot_samples_and_convergence(
        pipeline.logs["abs_trace"],
        samples,
        model,
        n_max_instances,
        wandb_section=wandb_section,
        save_path=save_path,
    )

    # NEW COLLECTION of everything for simplified export
    # Produce tensors of shape (bs, n_diff_steps, aoc_dim)
    exp_tensors = stack_dict_list(pipeline.logs["solver_stats"])

    # NEW VERSION: REMOVE ALL OF THE FOLLOWING
    # Variant 1: one tensor per batch item and timestep
    initial_state_list, final_state_list, input_list, output_list = [], [], [], []
    sample_idx_list, step_list = [], []
    for i in range(n_max_instances):
        for t in range(noise_scheduler.num_inference_steps):
            samples_dict = samples_dict_list[t]
            initial_state_list.append(samples_dict["initial_state"][i].detach().cpu())
            final_state_list.append(samples_dict["fixed_point"][i].detach().cpu())
            input_list.append(samples_dict["input_w_time"][i].detach().cpu())
            output_list.append(samples_dict["output"][i].detach().cpu())
            sample_idx_list.append(i)
            step_list.append(t)

    # reassign to sample_dict
    samples_dict["initial_state_list"] = initial_state_list
    samples_dict["final_state_list"] = final_state_list
    samples_dict["input_list"] = input_list
    samples_dict["sample_idx_list"] = sample_idx_list
    samples_dict["step_list"] = step_list
    return samples, samples_dict, exp_tensors  # deq_inj_0.detach().cpu()


def tensor_to_list(obj: Any) -> List[Any]:
    """
    JSON-encoder function for torch tensors and numpy arrays.

    Args:
        obj: Object to be encoded.

    Returns:
        Encoded object.
    """
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
