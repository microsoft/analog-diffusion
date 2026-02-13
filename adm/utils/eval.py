"""
Collect evalution and export functions here.
"""

import os
import torch
import wandb
import matplotlib.pyplot as plt
import copy
import numpy as np
import shutil
import json
from typing import Optional, Union, List, Dict, Any
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import pandas as pd
import seaborn as sns
from sklearn import linear_model
import torch

from adm.models.aoc.digital_twin.aoc_cell import AOCCell, QuantizeFunction
from adm.models.aoc.digital_twin.structured_model import FeedbackAOCModel

from adm.models.aoc.digital_twin_model import DigitalTwin
from adm.schedulers.scheduling_flow_matching import FlowMatchingScheduler
from adm.pipelines.pipeline_aocflow import AOCFlowPipeline as Pipeline

from adm.models.aoc.digital_twin.aoc_cell import SignalSaturation48


from adm.utils.aoc_utils.aoc_diffusion_utils import (
    get_deq_injection_from_previous_solution,
    get_solution_from_fixed_point,
)
from tqdm import tqdm

from adm.utils.utils import plot_image_grid
from adm.utils.aoc_utils.model_postprocessing import (
    get_arguments_from_aoccell,
    get_relaxed_fp_model,
)


def eval_with_error_per_iter(
    model: DigitalTwin,
    scheduler: FlowMatchingScheduler,
    error_stds: Optional[list[float]] = None,
    error_multipliers: Optional[list[float]] = None,
    seeds: list[int] = [0, 1],
    title: str = "",
    save_path: Optional[str] = None,
):
    """
    Evaluate the error robustness of the model by adding a deterministic error term to the output of each AOC iteration.
    """
    logs = {}
    scheduler = copy.deepcopy(scheduler)
    scheduler_explicit = copy.deepcopy(scheduler)
    scheduler_explicit.euler_selfiters = 1
    model = copy.deepcopy(model)

    assert error_stds is not None or error_multipliers is not None

    if error_stds is None:
        # Compute the correct beta dependent error channel-wise
        beta = model.unit_cell_.beta.detach().cpu().numpy().reshape(-1, 1)
        reg = linear_model.LinearRegression()
        std_min = np.asarray(
            [
                0.0022839221902886254,
                0.004402775424038722,
                0.005202048494289345,
                0.007780738643624891,
                0.010133909500849345,
                0.011490094078763169,
            ]
        ).reshape(-1, 1)
        beta_data = np.asarray([5, 10, 15, 20, 25, 30]).reshape(-1, 1)
        reg.fit(beta_data, std_min)
        error_stds = reg.predict(beta).reshape(1, -1)
        error_stds = [m * error_stds for m in error_multipliers]

    n = len(seeds)
    m = len(error_stds)
    fig, axs = plt.subplots(n, m, figsize=(3 * m, 3 * n), squeeze=False)
    fig_expl, axs_expl = plt.subplots(n, m, figsize=(3 * m, 3 * n), squeeze=False)
    fig.suptitle("Implicit" + title)
    fig_expl.suptitle("Explicit")
    fig_convergence, axs_convergence = plt.subplots(
        n, m, figsize=(3 * m, 3 * n), squeeze=False
    )
    fig_convergence.suptitle("Convergence")

    for j, error_std in enumerate(error_stds):
        for i, seed in enumerate(seeds):
            torch.manual_seed(seed)
            output_errors = torch.tensor(error_std, dtype=torch.float32) * torch.randn(
                1, model.config.aoc_dim
            )
            scheduler.model.output_errors = output_errors
            scheduler_explicit.model.output_errors = output_errors

            pipeline = Pipeline(unet=model, scheduler=scheduler).to("cuda")
            samples = pipeline(
                batch_size=7000,
                generator=torch.manual_seed(seed),
            ).images

            # Plotgrid 1: Convergence of implicit solver
            abs_trace = plot_fp_convergence_old(
                pipeline, ax=axs_convergence[i, j], show_r=False
            )

            # PLot grid 2: Results of implicit solver
            axs[i, j].scatter(samples[:, 0], samples[:, 1], c="r", alpha=0.25, s=5)
            if error_multipliers is not None:
                axs[i, j].set_title(
                    f"seed: {seed}, error_multiplier: {error_multipliers[j]:.2f} (std={error_std:.4f})"
                )
            else:
                axs[i, j].set_title(
                    f"seed: {seed}, error_std: {error_std} (std={error_std:.4f})"
                )

            pipeline_expl = Pipeline(unet=model, scheduler=scheduler_explicit).to(
                "cuda"
            )
            samples = pipeline_expl(
                batch_size=7000,
                generator=torch.manual_seed(seed),
            ).images

            # Plotgrid 3: Results of explicit solver
            axs_expl[i, j].scatter(samples[:, 0], samples[:, 1], c="r", alpha=0.25, s=5)
            if error_multipliers is not None:
                axs_expl[i, j].set_title(
                    f"seed: {seed}, error_multiplier: {error_multipliers[j]:.2f}"
                )
            else:
                axs_expl[i, j].set_title(f"seed: {seed}, error_std: {error_std}")

    fig.tight_layout()
    fig_expl.tight_layout()
    fig_convergence.tight_layout()

    if save_path is not None:
        fig.savefig(os.path.join(save_path, f"test_per_iter_err_implicit{title}.png"))
        fig_convergence.savefig(
            os.path.join(save_path, f"test_per_iter_err_convergence{title}.png")
        )

    logs[f"test_err_robust/per_iter_implicit" + title] = wandb.Image(fig)
    logs[f"test_err_robust/per_iter_explicit" + title] = wandb.Image(fig_expl)
    logs[f"test_err_robust/per_iter_convergence" + title] = wandb.Image(fig_convergence)

    plt.close(fig)
    plt.close(fig_expl)
    plt.close(fig_convergence)
    wandb.log(logs)
    return


def eval_with_error_per_fp(
    model: DigitalTwin,
    scheduler: FlowMatchingScheduler,
    error_stds: Optional[list[float]] = None,
    error_multipliers: Optional[list[float]] = None,
    seeds: list[int] = [0, 1],
    title: str = "",
    save_path: Optional[str] = None,
):
    """
    Evaluate the error robustness of the model by adding a deterministic error term to the output of each fixed-point search.
    """
    logs = {}
    scheduler = copy.deepcopy(scheduler)
    scheduler_explicit = copy.deepcopy(scheduler)
    scheduler_explicit.euler_selfiters = 1
    model = copy.deepcopy(model)

    assert error_stds is not None or error_multipliers is not None

    if error_stds is None:
        # Compute the correct beta dependent error channel-wise
        beta = model.unit_cell_.beta.detach().cpu().numpy().reshape(-1, 1)
        reg = linear_model.LinearRegression()
        std_min = np.asarray(
            [
                0.0022839221902886254,
                0.004402775424038722,
                0.005202048494289345,
                0.007780738643624891,
                0.010133909500849345,
                0.011490094078763169,
            ]
        ).reshape(-1, 1)
        beta_data = np.asarray([5, 10, 15, 20, 25, 30]).reshape(-1, 1)
        reg.fit(beta_data, std_min)
        error_stds = reg.predict(beta).reshape(1, -1)
        error_stds = [m * error_stds for m in error_multipliers]

    n = len(seeds)
    m = len(error_stds)
    fig, axs = plt.subplots(n, m, figsize=(3 * m, 3 * n), squeeze=False)
    fig_expl, axs_expl = plt.subplots(n, m, figsize=(3 * m, 3 * n), squeeze=False)
    fig.suptitle("Implicit" + title)
    fig_expl.suptitle("Explicit")
    fig_convergence, axs_convergence = plt.subplots(
        n, m, figsize=(3 * m, 3 * n), squeeze=False
    )
    fig_convergence.suptitle("Convergence")

    for j, error_std in enumerate(error_stds):
        for i, seed in enumerate(seeds):
            torch.manual_seed(seed)
            output_errors = torch.tensor(error_std, dtype=torch.float32) * torch.randn(
                1, model.config.aoc_dim
            )
            scheduler.model.output_errors_fixed_point = output_errors
            scheduler_explicit.model.output_errors_fixed_point = output_errors

            pipeline = Pipeline(unet=model, scheduler=scheduler).to("cuda")
            samples = pipeline(
                batch_size=7000,
                generator=torch.manual_seed(seed),
            ).images

            # Plotgrid 1: Convergence of implicit solver
            abs_trace = plot_fp_convergence_old(
                pipeline, ax=axs_convergence[i, j], show_r=False
            )

            # PLot grid 2: Results of implicit solver
            axs[i, j].scatter(samples[:, 0], samples[:, 1], c="r", alpha=0.25, s=5)
            if error_multipliers is not None:
                axs[i, j].set_title(
                    f"seed: {seed}, error_multiplier: {error_multipliers[j]:.2f}"
                )
            else:
                axs[i, j].set_title(f"seed: {seed}, error_std: {error_std}")

            pipeline_expl = Pipeline(unet=model, scheduler=scheduler_explicit).to(
                "cuda"
            )
            samples = pipeline_expl(
                batch_size=7000,
                generator=torch.manual_seed(seed),
            ).images

            # Plotgrid 3: Results of explicit solver
            axs_expl[i, j].scatter(samples[:, 0], samples[:, 1], c="r", alpha=0.25, s=5)
            if error_multipliers is not None:
                axs_expl[i, j].set_title(
                    f"seed: {seed}, error_multiplier: {error_multipliers[j]:.2f}"
                )
            else:
                axs_expl[i, j].set_title(f"seed: {seed}, error_std: {error_std}")

    fig.tight_layout()
    fig_expl.tight_layout()
    fig_convergence.tight_layout()

    if save_path is not None:
        fig.savefig(os.path.join(save_path, f"test_per_fp_err_implicit{title}.png"))
        fig_convergence.savefig(
            os.path.join(save_path, f"test_per_fp_err_convergence{title}.png")
        )

    logs[f"test_err_robust/per_fp_implicit" + title] = wandb.Image(fig)
    logs[f"test_err_robust/per_fp_explicit" + title] = wandb.Image(fig_expl)
    logs[f"test_err_robust/per_fp_convergence" + title] = wandb.Image(fig_convergence)

    plt.close(fig)
    plt.close(fig_expl)
    plt.close(fig_convergence)
    wandb.log(logs)
    return


def plot_fp_convergence_old(pipeline, ax, show_r=True):
    start_idx = 0
    abs_trace = np.array(pipeline.logs["abs_trace"])
    steps = torch.arange(start_idx, abs_trace.shape[1])
    abs_trace = abs_trace[:, start_idx:]

    # Generate colors using a colormap
    cmap = plt.get_cmap("plasma")  # You can choose any colormap you like
    norm = Normalize(vmin=0, vmax=abs_trace.shape[0])
    colors = cmap(norm(np.arange(abs_trace.shape[0])))

    # Plot each trace individually with different shades
    for trace, color in zip(abs_trace, colors):
        ax.plot(steps, trace, alpha=0.8, color=color)

    # Add a colorbar
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("Diffusion step")
    ax.set_yscale("log")

    props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)
    if show_r:
        ax.text(
            0.25,
            0.95,
            compute_num_iters(
                abs_trace, pipeline.unet.config.self_iters, explicit=False
            ),
            transform=ax.transAxes,
            fontsize=12,
            verticalalignment="top",
            bbox=props,
        )
    return abs_trace


def compute_num_iters(self_iters, abs_trace, explicit=False):
    if explicit:
        # num layers (= self_iters) * num_diffusion_steps
        return f"# AOC iters: {self_iters * abs_trace.shape[0]}"
    else:
        convergence_criterion = 1e-4
        num_steps_till_convergence = np.argmax(
            abs_trace < convergence_criterion, axis=1
        )
        min_iters = np.max(num_steps_till_convergence)
        if min_iters == 0:
            # No sample converged
            total_iters = "N/A"
            factor_more_iters_implicit = r"$\infty$"
        else:
            total_iters = min_iters * abs_trace.shape[0]
            factor_more_iters_implicit = min_iters / self_iters
        textstr = (
            f"# AOC iters: {total_iters}, "
            + r"$R=\frac{\# implicit}{\# explicit}=$"
            + f"{factor_more_iters_implicit}"
        )
        return textstr


def plot_fp_convergence(abs_trace, logs, self_iters, save_path=None):
    start_idx = 0
    abs_trace = np.array(abs_trace)
    steps = torch.arange(start_idx, abs_trace.shape[1])
    abs_trace = abs_trace[:, start_idx:]
    fig, ax = plt.subplots(1, 1)

    # Generate colors using a colormap
    cmap = plt.get_cmap("plasma")  # You can choose any colormap you like
    norm = Normalize(vmin=0, vmax=abs_trace.shape[0])
    colors = cmap(norm(np.arange(abs_trace.shape[0])))

    # Plot each trace individually with different shades
    for trace, color in zip(abs_trace, colors):
        ax.plot(steps, trace, alpha=0.8, color=color)

    # Add a colorbar
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("Diffusion step")
    ax.set_yscale("log")
    plt.title("Absolute Traces")
    plt.tight_layout()

    props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)
    ax.text(
        0.25,
        0.95,
        compute_num_iters(abs_trace, self_iters, explicit=False),
        transform=ax.transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=props,
    )
    if save_path is not None:
        plt.savefig(os.path.join(save_path + "_forward_trace.png"))
    logs["forward trace"] = wandb.Image(fig)
    plt.close()
    return abs_trace, logs


def plot_activations_histogram(
    activations: Union[List[torch.Tensor], torch.Tensor], bins=100, title="Activations"
):
    if isinstance(activations, list):
        activations = torch.cat([act.flatten() for act in activations], dim=0)

    fig, ax = plt.subplots()
    ax.hist(activations.detach().cpu().numpy(), bins=bins, alpha=0.5)
    ax.set_title(title)
    ax.set_xlabel("Activation Value")
    ax.set_ylabel("Frequency")

    max_abs_value = activations.abs().max().item()
    textstr = f"Max Abs Value: {max_abs_value:.2f}"
    props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)
    ax.text(
        0.05,
        0.95,
        textstr,
        transform=ax.transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=props,
    )
    plt.tight_layout()
    return fig


def plot_tanh_count(tanh_count, logs):
    # (#FP steps, batch dim)
    sat_left = np.array(tanh_count["sat_left"]).flatten()  # mean over FP dimension
    nonlin_left = np.array(tanh_count["nonlin_left"]).flatten()
    center = np.array(tanh_count["center"]).flatten()
    nonlin_right = np.array(tanh_count["nonlin_right"]).flatten()
    sat_right = np.array(tanh_count["sat_right"]).flatten()

    for count, label in zip(
        [sat_left, nonlin_left, center, nonlin_right, sat_right],
        ["sat_left", "nonlin_left", "center", "nonlin_right", "sat_right"],
    ):
        # plot a histogramme
        fig, ax = plt.subplots(1, 1)
        ax.hist(count, bins=100, density=False, alpha=0.7)
        ax.set_title(f"Histogram of Tanh Count ({label})")
        ax.set_xlabel("Number of channels")
        ax.set_ylabel("Count")
        logs[f"tanh_count/{label}"] = wandb.Image(fig)
        plt.close(fig)

    count_linear = sat_left + center + sat_right
    count_nonlinear = nonlin_left + nonlin_right

    if np.any(count_nonlinear == 0):
        ratio_linear_to_nonlinear = np.inf
    else:
        ratio_linear_to_nonlinear = (
            count_linear / count_nonlinear
        ).mean()  # mean over FP and batches
    logs["tanh_count/ratio_linear_to_nonlinear"] = ratio_linear_to_nonlinear

    count_sat = sat_left + sat_right
    count_non_sat = nonlin_left + nonlin_right + center
    ratio_sat_to_non_sat = (
        count_sat / count_non_sat
    ).mean()  # mean over FP and batches
    logs["tanh_count/ratio_sat_to_non_sat"] = ratio_sat_to_non_sat

    for count, label in zip(
        [count_linear, count_nonlinear],
        ["linear", "nonlinear"],
    ):
        # plot a histogramme
        fig, ax = plt.subplots(1, 1)
        ax.hist(count, bins=100, alpha=0.7)
        ax.set_title(f"Histogram of Tanh Count ({label})")
        ax.set_xlabel("Number of channels")
        ax.set_ylabel("Count")
        logs[f"tanh_count/{label}"] = wandb.Image(fig)
        plt.close(fig)

    return logs


def compute_num_iters(
    abs_trace, self_iters, explicit=False, convergence_criterion=1e-4
):
    if explicit:
        # num layers (= self_iters) * num_diffusion_steps
        return f"# AOC iters: {self_iters * abs_trace.shape[0]}"
    else:
        num_steps_till_convergence = np.argmax(
            abs_trace < convergence_criterion, axis=1
        )
        min_iters = np.max(num_steps_till_convergence)
        if min_iters == 0:
            # No sample converged
            total_iters = "N/A"
            factor_more_iters_implicit = r"$\infty$"
        else:
            total_iters = min_iters * abs_trace.shape[0]
            factor_more_iters_implicit = min_iters / self_iters
        textstr = (
            f"# AOC iters: {total_iters}, "
            + r"$R=\frac{\# implicit}{\# explicit}=$"
            + f"{factor_more_iters_implicit}"
        )
        return textstr


def plot_samples_and_convergence(
    abs_trace,
    samples,
    model,
    n_max_instances,
    wandb_section="export",
    save_path=None,
    plot_many_samples=True,
):
    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)

    wandb_logs = {}
    if model.unit_cell_.alpha is None:
        alpha = "0.0"
    elif (
        isinstance(model.unit_cell_.alpha, torch.Tensor)
        and len(torch.unique(model.unit_cell_.alpha)) > 1
    ):
        alpha = "channelwise, mean={:.2f}, max={:.2f}".format(
            model.unit_cell_.alpha.mean().item(), model.unit_cell_.alpha.max().item()
        )
    else:
        alpha = f"{float(model.unit_cell_.alpha.mean()):.2f}"

    if len(samples.shape) == 2:
        fig, ax = plt.subplots(1, 1)
        ax.scatter(samples[:n_max_instances, 0], samples[:n_max_instances, 1])
        ax.set_title(rf"Samples from DT, $\alpha={alpha}$")
        plt.tight_layout()
        wandb_logs[f"{wandb_section}/samples_expected_alpha={alpha}"] = wandb.Image(fig)
        if save_path is not None:
            plt.savefig(os.path.join(save_path, f"samples_expected_alpha={alpha}.png"))
        plt.close()

        if plot_many_samples:
            fig, ax = plt.subplots(1, 1)
            ax.scatter(samples[:, 0], samples[:, 1])
            ax.set_title(rf"Samples from DT, $\alpha={alpha}$")
            plt.tight_layout()
            wandb_logs[f"{wandb_section}/samples_3000_alpha={alpha}"] = wandb.Image(fig)
            # if save_path is not None:
            #     # plt.savefig(os.path.join(save_path, f"samples_expected_alpha={alpha:.2f}.png"))
            #     plt.savefig(save_path + f"samples_3000_alpha={alpha}.png")
            plt.close()

    elif len(samples.shape) == 4:
        # plot a grid of images
        n = int(np.sqrt(n_max_instances))
        fig = plot_image_grid(torch.tensor(samples[:n_max_instances]), nrow=n)
        fig.suptitle(rf"Samples from DT, $\alpha={alpha}$")
        wandb_logs[f"{wandb_section}/samples_3000_alpha={alpha}"] = wandb.Image(fig)
        plt.close()

    abs_trace, wandb_logs = plot_fp_convergence(
        abs_trace, wandb_logs, self_iters=model.config.self_iters, save_path=save_path
    )
    wandb_logs[f"{wandb_section}/abs_trace_alpha={alpha}"] = wandb_logs["forward trace"]
    del wandb_logs["forward trace"]
    wandb.log(wandb_logs)


def find_fixed_point(cell, iters=1000, iter_err=0, fp_err=0):
    """
    Find the fixed point of the AOCCell by iterating until convergence.
    """
    x = cell.bias.clone()
    x = torch.clip(
        x,
        cell.hardware_parameters.deq_input_min_max[0],
        cell.hardware_parameters.deq_input_min_max[1],
    )

    abs_trace = []
    with torch.no_grad():
        for _ in range(iters):
            x_prev = x.clone()
            x = cell(x) + iter_err
            abs_trace.append(torch.norm(x - x_prev, dim=-1).mean().item())

        hardware_params = cell.hardware_parameters
        final_saturation = SignalSaturation48(hardware_params.saturation).to("cuda")
        x = final_saturation(x)
        x = x + fp_err
    return x, abs_trace


def find_noisy_fixed_point_averaged(
    cell, iters=1000, repeats=100, average_iters=500, iter_err_std=0
):
    """
    Find the fixed point of the AOCCell by iterating until convergence.
    """
    x = cell.bias.clone()
    x = torch.clip(
        x,
        cell.hardware_parameters.deq_input_min_max[0],
        cell.hardware_parameters.deq_input_min_max[1],
    )

    fps = []
    with torch.no_grad():
        for _ in range(repeats):
            abs_trace = []
            xs = []
            for _ in range(iters):
                x_prev = x.clone()
                x = cell(x) + iter_err_std * torch.randn_like(x)
                xs.append(x.clone())
                abs_trace.append(torch.norm(x - x_prev, dim=-1).mean().item())

            x = torch.stack(xs[-average_iters:], dim=0).mean(dim=0)
            hardware_params = cell.hardware_parameters
            final_saturation = SignalSaturation48(hardware_params.saturation).to("cuda")
            x = final_saturation(x)
            fps.append(x.clone())
    x = torch.stack(fps, dim=0).mean(dim=0)
    return x, abs_trace


def load_and_eval_model_from_json(
    export_folder,
    model,
    n_max_instances,
    repeats=1,
    average_iters=1,
    iter_err_std=0.0,
):
    """ """

    # Load the config of the aoc instance (1 per model)
    with open(os.path.join(export_folder, "aoc_instance.json"), "r") as f:
        cfg = json.load(f)

    # Load the starting point of the diffusion iterate
    noise = np.load(
        os.path.join(export_folder, "initial_noise.npy")
    )  # shape (num_samples, 2)

    # Build first DEQ injection based on the input noise
    deq_input_0 = get_deq_injection_from_previous_solution(
        noise, diffusion_step=0, experiment_config=cfg
    )  # shape (num_samples, 48)

    # Load output projection model if it exists
    output_processing_model_path = os.path.join(
        export_folder, "output_processing_model.pth"
    )
    if os.path.exists(output_processing_model_path):
        output_processing_model = torch.load(output_processing_model_path, weights_only=False)
    else:
        output_processing_model = None

    # Load AOCCell arguments
    with open(
        os.path.join(export_folder, "digital_twin", "training_cell_args.json"), "r"
    ) as f:
        cell_args = json.load(f)

    # Overwrite cell args to hardware setting
    cell_args["normalise_matrix"] = True
    cell_args["beta"] = torch.tensor(cfg["ml_spec"]["beta"])
    cell_args["alpha"] = torch.tensor(cfg["ml_spec"]["alpha_0"])
    cell_args["init_scale"] = 1.0
    cell_args["scale_deq_inj_clipping_train"] = None

    cell_args["apply_weight_distortion"] = True
    # cell_args["apply_pd_crosstalk"] = True

    aoc_matrix = torch.tensor(cfg["interactions"], dtype=torch.float32)
    aoc_bias = deq_input_0

    abs_traces = []
    deq_injections = []
    for i in tqdm(range(cfg["ml_spec"]["num_inference_steps"])):
        matrix_structure = FeedbackAOCModel.from_aoc_components(
            aoc_matrix=aoc_matrix / aoc_matrix.abs().max(),
            aoc_bias=aoc_bias,
            apply_tanh_to_layer=[True],
            layer_shapes=[aoc_matrix.shape],
        )
        cell_args["matrix_structure"] = matrix_structure

        cell = AOCCell(**cell_args).to("cuda")
        cell.eval()
        fixed_point, abs_trace = find_noisy_fixed_point_averaged(
            cell,
            iters=1000,
            repeats=repeats,
            average_iters=average_iters,
            iter_err_std=iter_err_std,
        )
        abs_traces.append(abs_trace)
        deq_injections.append(aoc_bias)

        solution = get_solution_from_fixed_point(
            fixed_point=fixed_point, experiment_config=cfg
        )
        aoc_bias = get_deq_injection_from_previous_solution(
            previous_output=solution,
            diffusion_step=i + 1,
            experiment_config=cfg,
        )

    if output_processing_model is not None:
        solution = output_processing_model(solution)

    wandb_section = "imported"
    if iter_err_std > 0 or average_iters > 1 or repeats > 1:
        wandb_section = (
            f"imported_{iter_err_std:.4f}_avg_{average_iters}_repeats_{repeats}"
        )
    plot_samples_and_convergence(
        abs_traces,
        solution.detach().cpu(),
        model,
        n_max_instances,
        wandb_section=wandb_section,
        save_path=os.path.join(export_folder, "plots"),
        plot_many_samples=False,
    )

    # LOGGING TO WANDB
    wandb_logs = {}

    if solution.shape[1] == 2:
        fig, ax = plt.subplots(1, 1)
        ax.scatter(
            solution.detach().cpu()[:n_max_instances, 0],
            solution.detach().cpu()[:n_max_instances, 1],
        )
        ax.set_title(rf"Samples from imported config")
        plt.tight_layout()
        wandb_logs["samples_standard/imported"] = wandb.Image(fig)
        plt.close()

        # Compare generated samples with samples pre-export
        exported_samples = np.load(
            os.path.join(export_folder, "gt_tensors", "solutions.npy")
        )[:n_max_instances, -1]
        imported_samples = solution.detach().cpu().numpy()
        fig, ax = plt.subplots(1, 2, figsize=(6, 3))
        for i in range(2):
            ax[i].scatter(exported_samples[:, i], imported_samples[:, i], alpha=0.5, s=5)
            ax[i].plot(
                [min(exported_samples[:, i]), max(exported_samples[:, i])],
                [min(exported_samples[:, i]), max(exported_samples[:, i])],
                "k--",
                alpha=0.5,
            )
            ax[i].set_xlabel("DT groundtruth")
            ax[i].set_ylabel("DT imported")
            ax[i].set_title(f"Output channel {i}")
            rmse = np.sqrt(np.mean((exported_samples[:, i] - imported_samples[:, i]) ** 2))
            ax[i].text(
                0.05,
                0.95,
                f"RMSE: {rmse:.4f}",
                transform=ax[i].transAxes,
                fontsize=10,
                verticalalignment="top",
            )
        plt.tight_layout()
        plt.savefig(os.path.join(export_folder, "plots", f"imported_vs_exported.png"))
        plt.close()

    wandb_logs["imported/deq_injection"] = wandb.Image(
        plot_deq_injection(
            torch.cat(deq_injections, dim=0),
            save_path=os.path.join(export_folder, "plots"),
        )
    )

    wandb_logs["imported/aoc_matrix"] = wandb.Image(plot_aoc_matrix(cell))
    wandb.log(wandb_logs)


def eval_err_per_iter_from_json(
    deq_input_0, json_path, model, seeds, error_multipliers, save_path=None
):
    """ """

    # Compute the correct beta dependent-error channel-wise
    beta = model.unit_cell_.beta.detach().cpu().numpy().reshape(-1, 1)
    alpha = (
        model.unit_cell_.alpha.detach().cpu().numpy().mean()
        if model.unit_cell_.alpha is not None
        else 0.0
    )
    reg = linear_model.LinearRegression()
    std_min = np.asarray(
        [
            0.0022839221902886254,
            0.004402775424038722,
            0.005202048494289345,
            0.007780738643624891,
            0.010133909500849345,
            0.011490094078763169,
        ]
    ).reshape(-1, 1)
    beta_data = np.asarray([5, 10, 15, 20, 25, 30]).reshape(-1, 1)
    reg.fit(beta_data, std_min)
    error_stds = reg.predict(beta).reshape(1, -1)
    error_stds = [m * error_stds for m in error_multipliers]

    # Load the model from the json file
    with open(json_path, "r") as f:
        cfg = json.load(f)

    cell_args = get_arguments_from_aoccell(model.unit_cell_)
    cell_args["normalise_matrix"] = True
    cell_args["beta"] = torch.tensor(cfg["ml_spec"]["beta"])
    cell_args["alpha"] = cfg["ml_spec"]["alpha_0"]
    cell_args["init_scale"] = 1.0

    n = len(seeds)
    m = len(error_stds)
    fig, axs = plt.subplots(n, m, figsize=(3 * m, 3 * n), squeeze=False)
    fig.suptitle("Implicit, err_per_iter")

    for j, error_std in enumerate(error_stds):
        for i, seed in enumerate(seeds):
            torch.manual_seed(seed)

            aoc_matrix = torch.tensor(cfg["interactions"], dtype=torch.float32)
            aoc_bias = torch.tensor(deq_input_0, dtype=torch.float32)

            abs_traces = []
            for _ in tqdm(range(cfg["ml_spec"]["num_inference_steps"])):
                # Errors are constant per fp solve
                output_errors = torch.tensor(
                    error_std, dtype=torch.float32
                ) * torch.randn(1, model.config.aoc_dim)
                output_errors = output_errors.to("cuda")

                matrix_structure = FeedbackAOCModel.from_aoc_components(
                    aoc_matrix=aoc_matrix / aoc_matrix.abs().max(),
                    aoc_bias=aoc_bias,
                    apply_tanh_to_layer=[True],
                    layer_shapes=[aoc_matrix.shape],
                )
                cell_args["matrix_structure"] = matrix_structure

                cell = AOCCell(**cell_args).to("cuda")
                fixed_point, abs_trace = find_fixed_point(
                    cell, iters=800, iter_err=output_errors, fp_err=0
                )
                abs_traces.append(abs_trace)

                solution = get_solution_from_fixed_point(
                    fixed_point=fixed_point, experiment_config=cfg
                )
                aoc_bias = get_deq_injection_from_previous_solution(
                    previous_output=solution,
                    diffusion_step=i + 1,
                    experiment_config=cfg,
                )

            solution = solution.detach().cpu().numpy()
            axs[i, j].scatter(solution[:, 0], solution[:, 1], c="r", alpha=0.25, s=5)
            axs[i, j].set_title(
                f"seed: {seed}, err/err_curr: {error_multipliers[j]:.2f}"
            )

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(os.path.join(save_path, f"test_per_iter_err_implicit.png"))

    logs = {}
    logs[f"test_err_robust/per_iter_implicit_alpha={alpha}"] = wandb.Image(fig)
    plt.close()
    wandb.log(logs)


def eval_err_per_fp_from_json(
    deq_input_0, json_path, model, seeds, error_multipliers, save_path=None
):
    """ """

    # Compute the correct beta dependent-error channel-wise
    alpha = (
        model.unit_cell_.alpha.detach().cpu().numpy().mean()
        if model.unit_cell_.alpha is not None
        else 0.0
    )
    error_std = 2 * 0.0002 / (1 - alpha)
    error_stds = [m * error_std for m in error_multipliers]

    # Load the model from the json file
    with open(json_path, "r") as f:
        cfg = json.load(f)

    cell_args = get_arguments_from_aoccell(model.unit_cell_)
    cell_args["normalise_matrix"] = True
    cell_args["beta"] = torch.tensor(cfg["ml_spec"]["beta"])
    cell_args["alpha"] = cfg["ml_spec"]["alpha_0"]
    cell_args["init_scale"] = 1.0

    n = len(seeds)
    m = len(error_stds)
    fig, axs = plt.subplots(n, m, figsize=(3 * m, 3 * n), squeeze=False)
    fig.suptitle(f"Implicit, err_per_fp, std={error_std:.4f}")

    for j, error_std in enumerate(error_stds):
        for i, seed in enumerate(seeds):
            torch.manual_seed(seed)

            aoc_matrix = torch.tensor(cfg["interactions"], dtype=torch.float32)
            aoc_bias = torch.tensor(deq_input_0, dtype=torch.float32)

            abs_traces = []
            for _ in tqdm(range(cfg["ml_spec"]["num_inference_steps"])):
                # Errors are constant per fp solve
                output_errors = torch.tensor(
                    error_std, dtype=torch.float32
                ) * torch.randn(1, model.config.aoc_dim)
                output_errors = output_errors.to("cuda")

                matrix_structure = FeedbackAOCModel.from_aoc_components(
                    aoc_matrix=aoc_matrix / aoc_matrix.abs().max(),
                    aoc_bias=aoc_bias,
                    apply_tanh_to_layer=[True],
                    layer_shapes=[aoc_matrix.shape],
                )
                cell_args["matrix_structure"] = matrix_structure

                cell = AOCCell(**cell_args).to("cuda")
                fixed_point, abs_trace = find_fixed_point(
                    cell, iters=800, iter_err=0.0, fp_err=output_errors
                )
                abs_traces.append(abs_trace)

                solution = get_solution_from_fixed_point(
                    fixed_point=fixed_point, experiment_config=cfg
                )
                aoc_bias = get_deq_injection_from_previous_solution(
                    previous_output=solution,
                    diffusion_step=i + 1,
                    experiment_config=cfg,
                )

            solution = solution.detach().cpu().numpy()
            axs[i, j].scatter(solution[:, 0], solution[:, 1], c="r", alpha=0.25, s=5)
            axs[i, j].set_title(
                f"seed: {seed}, error_multiplier: {error_multipliers[j]:.2f}"
            )

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(os.path.join(save_path, f"test_per_fp_err_implicit.png"))

    logs = {}
    logs[f"test_err_robust/per_fp_implicit_alpha={alpha}"] = wandb.Image(fig)
    plt.close()
    wandb.log(logs)


def eval_err_per_iter_from_json_averaged(
    deq_input_0, json_path, model, seeds, error_multipliers, save_path=None
):
    """ """

    # Compute the correct beta dependent-error channel-wise
    beta = model.unit_cell_.beta.detach().cpu().numpy().reshape(-1, 1)
    alpha = (
        model.unit_cell_.alpha.detach().cpu().numpy().mean()
        if model.unit_cell_.alpha is not None
        else 0.0
    )
    # reg = linear_model.LinearRegression()
    # std_min = np.asarray([0.0022839221902886254, 0.004402775424038722, 0.005202048494289345, 0.007780738643624891, 0.010133909500849345, 0.011490094078763169]).reshape(-1, 1)
    # beta_data = np.asarray([5, 10, 15, 20, 25, 30]).reshape(-1, 1)
    # reg.fit(beta_data, std_min)
    # error_stds = reg.predict(beta).reshape(1, -1)
    # error_stds = [m * error_stds for m in error_multipliers]
    noise_std = model.analog_noise_std

    # Load the model from the json file
    with open(json_path, "r") as f:
        cfg = json.load(f)

    cell_args = get_arguments_from_aoccell(model.unit_cell_)
    cell_args["normalise_matrix"] = True
    cell_args["beta"] = torch.tensor(cfg["ml_spec"]["beta"])
    cell_args["alpha"] = cfg["ml_spec"]["alpha_0"]
    cell_args["init_scale"] = 1.0

    n = len(seeds)
    fig, axs = plt.subplots(n, figsize=(3, 3 * n), squeeze=False)
    fig.suptitle("Implicit, err_per_iter")

    for i, seed in enumerate(seeds):
        torch.manual_seed(seed)

        aoc_matrix = torch.tensor(cfg["interactions"], dtype=torch.float32)
        aoc_bias = torch.tensor(deq_input_0, dtype=torch.float32)

        abs_traces = []
        for _ in tqdm(range(cfg["ml_spec"]["num_inference_steps"])):
            # Errors are constant per fp solve
            output_errors = torch.tensor(error_std, dtype=torch.float32) * torch.randn(
                1, model.config.aoc_dim
            )
            output_errors = output_errors.to("cuda")

            matrix_structure = FeedbackAOCModel.from_aoc_components(
                aoc_matrix=aoc_matrix / aoc_matrix.abs().max(),
                aoc_bias=aoc_bias,
                apply_tanh_to_layer=[True],
                layer_shapes=[aoc_matrix.shape],
            )
            cell_args["matrix_structure"] = matrix_structure

            cell = AOCCell(**cell_args).to("cuda")
            fixed_point, abs_trace = find_fixed_point(
                cell, iters=800, iter_err=output_errors, fp_err=0
            )
            abs_traces.append(abs_trace)

            solution = get_solution_from_fixed_point(
                fixed_point=fixed_point, experiment_config=cfg
            )
            aoc_bias = get_deq_injection_from_previous_solution(
                previous_output=solution,
                diffusion_step=i + 1,
                experiment_config=cfg,
            )

            solution = solution.detach().cpu().numpy()
            axs[i, j].scatter(solution[:, 0], solution[:, 1], c="r", alpha=0.25, s=5)
            axs[i, j].set_title(
                f"seed: {seed}, err/err_curr: {error_multipliers[j]:.2f}"
            )

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(os.path.join(save_path, f"test_per_iter_err_implicit.png"))

    logs = {}
    logs[f"test_err_robust/per_iter_implicit_alpha={alpha}"] = wandb.Image(fig)
    plt.close()
    wandb.log(logs)


def plot_deq_injection(deq_inj_total, save_path=None):
    """
    Plot a histogram of the deq injection.
    """
    fig, ax = plt.subplots(1, 1)
    ax.hist(deq_inj_total.flatten().detach().cpu().numpy(), bins=100, alpha=0.5)
    ax.set_title("Histogram of DEQ Injection")
    ax.set_xlabel("DEQ Injection Value")
    ax.set_ylabel("Frequency")

    max_value = deq_inj_total.max().item()
    min_value = deq_inj_total.min().item()
    mean_value = deq_inj_total.mean().item()
    std_value = deq_inj_total.std().item()

    textstr = (
        f"Max: {max_value:.2f}\n"
        f"Min: {min_value:.2f}\n"
        f"Mean: {mean_value:.2f}\n"
        f"Std: {std_value:.2f}"
    )
    props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)
    ax.text(
        0.05,
        0.95,
        textstr,
        transform=ax.transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=props,
    )
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(os.path.join(save_path, "deq_injection.png"))
    return fig


def plot_aoc_matrix(cell):
    """
    Plot a heatmap of the AOC matrix.
    """
    fig, ax = plt.subplots(1, 1)
    cax = ax.matshow(cell.matrix.detach().cpu().numpy(), cmap="viridis")
    fig.colorbar(cax)
    ax.set_title(
        f"Layer order: {cell.matrix_structure.layer_order} (id={wandb.summary['layout_id']}), in_pos={cell.matrix_structure.input_positions}, out_pos={cell.matrix_structure.output_positions}"
    )
    plt.tight_layout()
    return fig
