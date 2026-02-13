"""
Model post-processing utilities for AOCFlow models.
"""

import os
import torch
import wandb
import matplotlib.pyplot as plt
import copy
import numpy as np
import json
from typing import Optional, Union, List, Dict, Any
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from sklearn import linear_model
import torch

from adm.models.aoc.digital_twin.aoc_cell import AOCCell, SignalSaturation48
from adm.models.aoc.digital_twin.structured_model import (
    FeedbackAOCModel,
    FeedforwardAOCModel,
)
from adm.models.aoc.digital_twin_model import DigitalTwin
from adm.schedulers.scheduling_flow_matching import FlowMatchingScheduler
from adm.pipelines.pipeline_aocflow import AOCFlowPipeline as Pipeline

from adm.models.aoc.digital_twin.cell_parameters import from_config_file
from adm.utils.aoc_utils.aoc_diffusion_utils import (
    get_deq_injection_from_previous_solution,
    get_solution_from_fixed_point,
)
from tqdm import tqdm
from adm.models.aoc.digital_twin.aoc_cell import QuantizeFunction


def get_arguments_from_aoccell(cell: AOCCell):
    """
    Get the arguments from the AOCCell.
    """
    args = {
        "matrix_structure": copy.deepcopy(cell.matrix_structure),
        # Non-idealities & Hardware parameters
        "hardware_parameters": cell.hardware_parameters,
        "alpha": cell.alpha,
        "beta": cell.beta,
        "gamma": cell.gamma,
        "apply_tanh_to_indices": cell.apply_tanh_to_indices,
        "apply_weight_distortion": cell._apply_weight_distortion,
        "normalise_matrix": cell._normalise_matrix,
        "apply_input_efficiencies": cell._apply_input_efficiencies,
        "apply_output_efficiencies": cell._apply_output_efficiencies,
        "apply_pbs_crosstalk": cell._apply_pbs_crosstalk,
        "apply_pd_crosstalk": cell._apply_pd_crosstalk,
        "apply_slm_darkness": cell._apply_slm_darkness,
        "init_scale": cell.scale.item(),
        "scale_deq_bias_with_beta": cell.scale_deq_bias_with_beta,
        "new_closed_loop_correction": cell.new_closed_loop_correction,
    }

    return args


def update_nsteps(model, num_inference_steps=10):
    """
    Adjust model to use `num_inference_steps` steps for the diffusion process.
    """
    # FIXME: Build this!
    return model


def get_normalized_model(
    model,
    channelwise=False,
    beta_min=0.0,
    beta_max=28.0,
    alpha_min=0.0,
    undo_weight_distortion=False,
):
    """
    Get a normalized model from the original model.
    In the normalized model the matrix is normalized to 1 and all scaling is contained in beta.
    """
    if isinstance(model, DigitalTwin):
        cell = model.unit_cell_
    elif isinstance(model, AOCCell):
        cell = model
    else:
        raise ValueError(
            "Model must be an instance of DigitalTwinWeightTied or AOCCell."
        )

    if cell._normalise_matrix and not channelwise:
        return model, None, None

    # Just to compute the new beta_max
    if not cell._apply_weight_distortion and undo_weight_distortion:
        # FIXME: Clean this up
        new_cell, errors = compensate_weight_distortion(cell, channelwise)
        beta_prev = cell.matrix.abs().max(dim=0).values.detach()
        if cell.beta is not None:
            beta_prev *= cell.beta

        if channelwise == "beta":
            alpha = 1 - (beta_max / beta_prev)
            beta_min = beta_min / (1 - alpha)
            beta_prev = beta_prev.clamp(min=beta_min)
        elif channelwise == "alpha":
            # FIXME: This somehow doesn't work yet but even without it we get valid models just with channelwise beta
            # if cell.new_closed_loop_correction:
            #     alpha_min = alpha_min * cell.closed_loop_params.corr_alpha.max()

            # alpha = 1 - beta_max / beta_prev
            # alpha = torch.clip(alpha, min=alpha_min)
            # beta_prev = beta_max / (1 - alpha)
            pass
        else:
            beta_prev = beta_prev.max().item()
        beta_max *= beta_prev / new_cell.beta

    if channelwise:
        # If channelwise alpha/beta is used, we need to normalize the matrix per channel
        beta = cell.matrix.abs().max(dim=0).values.detach()

        if channelwise == "beta":
            alpha = 1 - (beta_max / cell.matrix.abs().max().item())
            beta_min = beta_min / (1 - alpha)
            beta = torch.clip(beta, min=beta_min)

        elif channelwise == "alpha":
            # beta_min is determined by alpha_min
            if cell.new_closed_loop_correction:
                alpha_min = alpha_min * cell.closed_loop_params.corr_alpha.max()

            alpha = 1 - beta_max / beta
            alpha = torch.clip(alpha, min=alpha_min)
            beta = beta_max / (1 - alpha)

        else:
            raise ValueError("`channelwise` must in [False, 'beta', 'alpha']")

        normalized_matrix = cell.matrix / beta.unsqueeze(0)
        new_bias = adapt_closed_loop_correction(
            cell, beta_prev=beta.max(), beta_new=beta
        )
    else:
        beta = cell.matrix.abs().max().item()
        normalized_matrix = cell.matrix / beta
        if cell.beta is not None:
            # If the model has already been normalized with a beta, we need to take that into account
            beta *= cell.beta

        alpha = 1 - (beta_max / beta)
        new_bias = cell.bias

    matrix_str_cls = type(cell.matrix_structure)
    matrix_structure_normalized = matrix_str_cls.from_aoc_components(
        aoc_matrix=normalized_matrix.detach(),
        aoc_bias=new_bias.detach(),
        apply_tanh_to_layer=[True],
        layer_shapes=[cell.matrix.shape],
        input_positions=cell.matrix_structure.input_positions,
        output_positions=cell.matrix_structure.output_positions,
    )

    cell_args = get_arguments_from_aoccell(cell)
    # Normalize the matrix and move all scale to beta
    cell_args["matrix_structure"] = matrix_structure_normalized
    cell_args["init_scale"] = 1.0
    cell_args["beta"] = beta  # beta.item()
    cell_args["normalise_matrix"] = True

    normalized_cell = AOCCell(**cell_args)

    if not cell._apply_weight_distortion and undo_weight_distortion:
        print("Undoing weight distortion...")
        normalized_cell, errors = compensate_weight_distortion(
            normalized_cell, channelwise
        )

    if isinstance(model, DigitalTwin):
        # Set the new model as the unit cell of the original model
        new_model = copy.deepcopy(model)
        new_model.unit_cell_ = normalized_cell
        return new_model, alpha, beta

    return normalized_cell, alpha, beta


def compensate_weight_distortion(cell, channelwise):
    """
    This works extremely well to compensate weight distortion at roughly 8 bit accuracy.
    It's quite complicated though and I lost my sheet of paper where I derived it, so pray it doesn't break. ;)
    """
    # Make this compatible with normalized matrix model where matrix.abs().max()==1 and beta contains the scale
    # weights means the total weights including beta
    weights = cell.matrix.detach().cpu()
    if cell.beta is not None:
        weights *= cell.beta
    beta_prev = weights.abs().max(dim=0).values

    weights_pos = torch.clamp(weights, min=0)
    weights_neg = torch.clamp(weights, max=0).abs()

    a_pos, b_pos, c_pos = cell.hardware_parameters.weight_distortion_pos.t()
    a_neg, b_neg, c_neg = cell.hardware_parameters.weight_distortion_neg.t()

    c_diff = c_pos - c_neg
    c_pos = c_diff.clamp(min=0)
    c_neg = c_diff.clamp(max=0).abs()

    # Start values of the 2 betas
    beta_pos = (weights_pos / b_pos).max(dim=0).values
    beta_neg = (weights_neg / b_neg).max(dim=0).values

    # Iterate to refine betas
    for i in range(30):
        # beta = max(beta_pos, beta_neg)
        beta = torch.where(beta_pos > beta_neg, beta_pos, beta_neg)

        if not channelwise:
            beta = beta.max().item()

        weights_pos_corr = weights_pos / beta
        weights_neg_corr = weights_neg / beta

        weights_pos_corr = -b_pos / (2 * a_pos) - torch.sqrt(
            (b_pos / (2 * a_pos)) ** 2 - c_pos / a_pos + weights_pos_corr / a_pos
        )
        weights_neg_corr = -b_neg / (2 * a_neg) - torch.sqrt(
            (b_neg / (2 * a_neg)) ** 2 - c_neg / a_neg + weights_neg_corr / a_neg
        )

        # weights_new = weights_pos_corr - weights_neg_corr
        # weights_pos_corr = torch.clamp(weights_pos_corr, min=0)
        # weights_neg_corr = torch.clamp(weights_neg_corr, min=0)

        beta_pos *= weights_pos_corr.max(dim=0).values
        beta_neg *= weights_neg_corr.max(dim=0).values
        print(beta_pos, beta_neg)

    weights = (weights_pos_corr - weights_neg_corr) * beta

    errors = eval_wd_compensation(cell, weights)

    beta = weights.abs().max(dim=0).values

    if not channelwise:
        beta = beta.max().item()
        beta_prev = beta_prev.max().item()

    new_bias = adapt_closed_loop_correction(cell, beta_prev=beta_prev, beta_new=beta)

    matrix_str_cls = type(cell.matrix_structure)
    matrix_structure_compensated = matrix_str_cls.from_aoc_components(
        aoc_matrix=weights / beta,
        aoc_bias=new_bias.detach(),
        apply_tanh_to_layer=[True],
        layer_shapes=[cell.matrix.shape],
        input_positions=cell.matrix_structure.input_positions,
        output_positions=cell.matrix_structure.output_positions,
    )
    cell_args = get_arguments_from_aoccell(cell)
    cell_args["beta"] = beta
    cell_args["normalise_matrix"] = True
    cell_args["init_scale"] = 1.0
    cell_args["matrix_structure"] = matrix_structure_compensated
    cell_args["apply_weight_distortion"] = True

    new_cell = AOCCell(**cell_args)
    return new_cell, errors


def adapt_closed_loop_correction(cell, beta_prev, beta_new):
    """
    The closed-loop-correction contains offsets depending on beta, so if beta changes,
    the bias needs to be adapted to compensate the change in these offsets.
    """
    cell = cell.to(beta_prev.device)
    if cell.new_closed_loop_correction:
        # Correct the closed-loop-correction for new beta
        offset_diff = (
            (beta_prev - beta_new)
            * cell.closed_loop_params.corr_scale
            / cell.closed_loop_params.corr_deq_inj
        )
    else:
        # Correct the closed-loop-correction for new beta (see AOCCell.closed_loop_correction)
        offset_orig = (
            cell.scaling
            * cell.solution_to_adc_ratio
            * (cell.dc_offset + beta_prev * cell.linear_offset)
        )
        offset_new = (
            cell.scaling
            * cell.solution_to_adc_ratio
            * (cell.dc_offset + beta_new * cell.linear_offset)
        )
        offset_diff = (offset_orig - offset_new).reshape(cell.bias.shape)

    new_bias = cell.bias + offset_diff.to(cell.bias.device)
    return new_bias


def eval_wd_compensation(model, weights_corrected=None, savepath="."):
    # assert not model._apply_weight_distortion, "Model must have been trained without weight distortion for evaluation."
    model = copy.deepcopy(model).cpu()
    model._apply_weight_distortion = True

    weights = model.matrix.detach()
    weights_corrupted = model.get_distorted_weight_matrix(weights) * weights.abs().max()
    weights_corr_corrupted = (
        model.get_distorted_weight_matrix(weights_corrected)
        * weights_corrected.abs().max()
    )

    fig, ax = plt.subplots(1, 6, figsize=(20, 3))
    plt.colorbar(ax[0].imshow(weights), ax=ax[0])
    ax[0].set_title("Original weights")
    plt.colorbar(ax[1].imshow(weights_corrupted), ax=ax[1])
    ax[1].set_title("Corrupted weights")
    plt.colorbar(ax[2].imshow(weights - weights_corrupted), ax=ax[2])
    ax[2].set_title("Uncorrected Error")
    plt.colorbar(ax[3].imshow(weights_corrected), ax=ax[3])
    ax[3].set_title("Corrected weights")
    plt.colorbar(ax[4].imshow(weights_corr_corrupted), ax=ax[4])
    ax[4].set_title("Corrected & corrupted weights")
    plt.colorbar(ax[5].imshow(weights - weights_corr_corrupted), ax=ax[5])
    ax[5].set_title(
        "Corrected Error, beta={:.2f}".format(weights_corrected.abs().max().item())
    )
    plt.tight_layout()
    plt.savefig(os.path.join(savepath, "wd_compensation.png"))

    errors = weights_corr_corrupted - weights
    return errors


def get_relaxed_fp_model(model, alpha: Union[float, torch.Tensor]):
    """
    Get a relaxed fixed point model from the original model by adding an alpha-term and scaling the remaining parts correspondingly.
    """
    # # Get the original model
    # if alpha == 0:
    #     return model

    # assert 0 < alpha < 1, "Alpha must be between 0 and 1."
    # assert (
    #     model.alpha is None or model.alpha == 0
    # ), "Alpha must be 0 in the original model."

    if isinstance(model, DigitalTwin):
        cell = model.unit_cell_
    elif isinstance(model, AOCCell):
        cell = model
    else:
        raise ValueError(
            "Model must be an instance of DigitalTwinWeightTied or AOCCell."
        )

    assert (
        cell._normalise_matrix
    ), "AOCCell must have normalized_matrix=True. Use get_normalized_model() first."

    cell = cell.cpu()
    if not isinstance(alpha, torch.Tensor):
        alpha = torch.tensor(alpha) * torch.ones(cell.matrix.shape[1])
    alpha = alpha.to(device=cell.bias.device)

    if cell.new_closed_loop_correction:
        # ((1 - alpha) offset - offset) / offset_scaling
        offset_diff = (
            -alpha
            * cell.closed_loop_params.corr_offset
            / cell.closed_loop_params.corr_deq_inj
        )
        new_bias = (1 - alpha) * cell.bias + offset_diff.to(cell.bias.device)
        alpha_corrected = (alpha / cell.closed_loop_params.corr_alpha).squeeze()
    else:
        # Correct the closed-lopp-correction for new beta (see AOCCell.closed_loop_correction)
        offset_orig = (
            cell.scaling
            * cell.solution_to_adc_ratio
            * (cell.dc_offset + cell.beta * cell.linear_offset)
        )
        offset_new = (
            cell.scaling
            * cell.solution_to_adc_ratio
            * (cell.dc_offset + (1 - alpha) * cell.beta * cell.linear_offset)
        )
        offset_diff = (1 - alpha) * offset_orig - offset_new
        new_bias = (1 - alpha) * cell.bias + offset_diff.to(cell.bias.device)
        alpha_corrected = alpha

    matrix_str_cls = type(cell.matrix_structure)
    new_matrix_structure = matrix_str_cls.from_aoc_components(
        aoc_matrix=cell.matrix,
        aoc_bias=new_bias,
        apply_tanh_to_layer=[True],
        layer_shapes=[cell.matrix.shape],
        input_positions=cell.matrix_structure.input_positions,
        output_positions=cell.matrix_structure.output_positions,
    )

    cell_args = get_arguments_from_aoccell(cell)
    cell_args["matrix_structure"] = new_matrix_structure
    cell_args["alpha"] = alpha_corrected
    cell_args["beta"] = cell.beta * (1 - alpha)

    relaxed_cell = AOCCell(**cell_args)

    if isinstance(model, DigitalTwin):
        # Set the new model as the unit cell of the original model
        new_model = copy.deepcopy(model)
        new_model.unit_cell_ = relaxed_cell
        # Need to scale the whole deq injection meaning 1) bias 2) time embedding and 3) input
        new_model.time_embedding_.data *= 1 - alpha.to(
            device=new_model.time_embedding_.device
        )
        return new_model, alpha_corrected

    return relaxed_cell, alpha_corrected


def get_quantized_model(model, bitwidth=9):
    """
    Get a quantized model from the original model.
    """
    if isinstance(model, DigitalTwin):
        cell = model.unit_cell_
    elif isinstance(model, AOCCell):
        cell = model
    else:
        raise ValueError(
            "Model must be an instance of DigitalTwinWeightTied or AOCCell."
        )

    assert (
        cell._normalise_matrix
    ), "AOCCell must have normalised_matrix=True. Use get_normalized_model() first."

    quantized_matrix, scale, _ = QuantizeFunction.quantize(
        cell.matrix,
        n_bit=bitwidth,
        move_zero_point=False,
    )

    matrix_str_cls = type(cell.matrix_structure)
    matrix_structure = matrix_str_cls.from_aoc_components(
        aoc_matrix=quantized_matrix / quantized_matrix.abs().max(),
        aoc_bias=cell.bias,
        apply_tanh_to_layer=[True],
        layer_shapes=[cell.matrix.shape],
        input_positions=cell.matrix_structure.input_positions,
        output_positions=cell.matrix_structure.output_positions,
    )

    cell.matrix_structure = matrix_structure

    if isinstance(model, DigitalTwin):
        # Set the new model as the unit cell of the original model
        quantized_model = copy.deepcopy(model)
        quantized_model.unit_cell_ = cell
    else:
        quantized_model = cell
    return quantized_model
