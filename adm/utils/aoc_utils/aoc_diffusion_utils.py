import torch
import json
import os
import numpy as np


def get_solution_from_fixed_point(
    fixed_point: torch.Tensor, experiment_config: dict, hardware_result=False
):
    """
    Extracts solution from AOC fixed_point tensor.
    Selects values at ouput indices from fixed_point and applies output scaling.

    Args:
        fixed_point (torch.Tensor): Fixed point tensor from AOC (fixed_point.shape == AOC_dim, e.g. AOC_dim == 48).
        experiment_config (dict): Experiment configuration as loaded from .json file (containing 'output_indices' and 'out_scaling' as keys in 'ml_spec').

    Returns:
        torch.Tensor: Solution tensor (shape == problem_dim, e.g. problem_dim == 2 for moons).
    """
    if not isinstance(fixed_point, torch.Tensor):
        fixed_point = torch.tensor(fixed_point)

    if len(fixed_point.shape) == 1:
        fixed_point = fixed_point.reshape(1, -1)

    # Apply closed-loop-correction (inverse) of fixed-point is obtained from hardware
    if hardware_result and "fp_correction_offset" in experiment_config["ml_spec"]:
        fixed_point = fixed_point - experiment_config["ml_spec"]["fp_correction_offset"]
        fixed_point = fixed_point / experiment_config["ml_spec"]["fp_correction_scale"]

    output_indices = experiment_config["ml_spec"]["output_indices"]
    solutions = fixed_point[:, output_indices[0] : output_indices[-1] + 1]
    solutions = solutions * experiment_config["ml_spec"]["out_scaling"]
    return solutions


def get_deq_injection_from_previous_solution(
    previous_output: torch.Tensor, diffusion_step: int, experiment_config: dict
):
    """
    Computes the deq input for the new (current) diffusion step, given the unpadded solution from the previous step (the output from `get_solution_from_fixed_point`).

    Args:
        previous_output (torch.Tensor): Output from the previous step (shape == problem_dim, e.g. problem_dim == 2 for moons).
        diffusion_step (int): Current diffusion step.
        experiment_config (dict): Experiment configuration as loaded from .json file.

    Returns:
        torch.Tensor: DEQ input for the current diffusion step (shape == AOC_dim, e.g. AOC_dim == 48).
    """
    if not isinstance(previous_output, torch.Tensor):
        previous_output = torch.tensor(previous_output)

    if len(previous_output.shape) == 1:
        previous_output = previous_output.reshape(1, -1)

    bias = torch.tensor(experiment_config["ml_spec"]["bias"]).reshape(1, -1)
    in_scaling = torch.tensor(experiment_config["ml_spec"]["in_scaling"])
    time_embedding = torch.tensor(
        experiment_config["ml_spec"]["time_embedding"]
    ).reshape(1, -1)
    input_indices = torch.tensor(experiment_config["ml_spec"]["input_indices"])
    output_indices = torch.tensor(experiment_config["ml_spec"]["output_indices"])
    num_inference_steps = torch.tensor(
        experiment_config["ml_spec"]["num_inference_steps"]
    )
    if experiment_config["ml_spec"]["alpha_0"] is not None:
        alpha = experiment_config["ml_spec"]["alpha_0"]
    else:
        alpha = 0.0

    alpha = torch.tensor(alpha)
    alpha_correction = torch.tensor(
        experiment_config["ml_spec"].get("alpha_correction", 1.0)
    )

    # solution in correct indices, padded
    conditioning = torch.zeros(previous_output.shape[0], bias.shape[-1])
    # To implement the Euler step, i.e., x_t+1 = x_t + model(x_t+1)
    conditioning[:, output_indices] = previous_output.cpu()
    # No-op for feedback models but required for feedforward models, to evaluate the model at the correct input
    conditioning[:, input_indices] = previous_output.cpu()

    conditioning = conditioning * in_scaling * (1 - alpha * alpha_correction)
    time = (diffusion_step / num_inference_steps) * in_scaling * time_embedding
    return bias + conditioning + time


def test_calculation_of_new_deq_injection(export_folder, step, verbose=False):
    """
    Tests the above function by comparing the computed DEQ input with the ground truth DEQ input from the json file.
    """

    with open(os.path.join(export_folder, "aoc_instance.json"), "r") as f:
        cfg = json.load(f)

    fixed_points = torch.tensor(np.load(os.path.join(export_folder, "gt_tensors", "fixed_points.npy")))
    solutions = torch.tensor(np.load(os.path.join(export_folder, "gt_tensors", "solutions.npy")))
    deq_inputs = torch.tensor(np.load(os.path.join(export_folder, "gt_tensors", "deq_inputs.npy")))

    output = get_solution_from_fixed_point(
        fixed_point=fixed_points[:, step - 1],
        experiment_config=cfg,
    )

    assert torch.allclose(output, solutions[:, step - 1], atol=1e-5), "Output does not match ground truth."

    deq_input_computed = get_deq_injection_from_previous_solution(
        previous_output=output,
        diffusion_step=step,
        experiment_config=cfg,
    )

    deq_input_gt = deq_inputs[:, step]

    if verbose:
        print("Deq input computed:", deq_input_computed)
        print("Deq input gt:", deq_input_gt)

    assert torch.allclose(
        deq_input_computed, deq_input_gt, atol=1e-5
    ), "Deq input does not match ground truth."
    print("Computed DEQ input matches ground truth.")


def check_new_export(export_folder):
    with open(os.path.join(export_folder, "sample_0", "step_0.json"), "r") as f:
        config_old = json.load(f)

    with open(os.path.join(export_folder, "aoc_instance.json"), "r") as f:
        config_new = json.load(f)

    assert np.allclose(
        config_old["interactions"], config_new["interactions"]
    )

    ml_keys = [
        "alpha_0",
        "beta",
        "bias",
        "time_embedding",
        "output_indices",
        "alpha_correction",
        "num_inference_steps",
        "fp_correction_offset",
        "fp_correction_scale",
        "in_scaling",
        "out_scaling"
    ]

    for key in ml_keys:
        assert np.allclose(config_old["ml_spec"][key], config_new["ml_spec"][key]), f"Mismatch in {key}"

    deq_input_0 = np.load(export_folder + "/deq_input_0.npy")
    deq_input_0_new = np.load(os.path.join(export_folder, "deq_inputs.npy"))[:, 0]
    deq_input_0_new_new = get_deq_injection_from_previous_solution(
        np.load(os.path.join(export_folder, "initial_noise.npy")),
        diffusion_step=0,
        experiment_config=config_new,
    )
    assert np.allclose(deq_input_0[:len(deq_input_0_new)], deq_input_0_new), "Mismatch in deq_input_0"
    assert np.allclose(deq_input_0[:len(deq_input_0_new)], deq_input_0_new_new), "Mismatch in deq_input_0_new_new"



    print("New export works perfectly.")
