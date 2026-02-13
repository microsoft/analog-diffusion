"""
Contains functions to optimize the SLM layout and scalings
to match AOCCell to standard tanh-MLPs.
"""

import torch
from typing import Optional, Dict, Union, Tuple
import copy
from omegaconf import DictConfig
import itertools
import matplotlib.pyplot as plt

from adm.models.aoc.digital_twin.structured_model import (
    FeedbackAOCModel,
    FeedforwardAOCModel,
)
from adm.models.aoc.digital_twin.aoc_cell import AOCCell


def optimize_slm_layout(
    sequential_model: torch.nn.Sequential,
    aoc_config: Union[Dict, DictConfig],
    model_type: str,
    data: Optional[torch.Tensor] = None,
    output_only: bool = False,
    save_layout: bool = False,
) -> Tuple:
    """
    Optimize the SLM layout for the given AOC cell.
    A multi-layer model can be implemented via different layouts of the AOC blockmatrix.
    This function finds the best layout by comparing the output of the AOCCell with non-idealities with
    the output of the idealized version without any non-idealities.
    """

    print("Optimizing SLM layout...")

    # Optimization compares output of AOCCell with idealized version without
    # distortion and crosstalk
    aoc_config_ideal = copy.deepcopy(aoc_config)
    aoc_config_ideal["apply_input_efficiencies"] = False
    aoc_config_ideal["apply_weight_distortion"] = False
    aoc_config_ideal["apply_pd_crosstalk"] = False
    aoc_config_ideal["apply_pbs_crosstalk"] = False

    # Get the idealized SLM layout
    num_layers = 0
    for layer in sequential_model:
        if isinstance(layer, torch.nn.Linear):
            if num_layers == 0:
                data_shape = layer.weight.shape[1]
            torch.nn.init.xavier_uniform_(layer.weight)
            num_layers += 1

    if model_type == "feedback":
        matrix_cls = FeedbackAOCModel
    elif model_type == "feedforward":
        matrix_cls = FeedforwardAOCModel
        num_layers += 1  # one additional layer for feedforward model
    else:
        raise ValueError(f"Model type {model_type} not recognized.")

    if data is None:
        data = torch.zeros((10000, data_shape))

    def forward(model, data):
        output = model(data)
        for _ in range(num_layers - 1):
            output = model(output)
        return output.detach()

    mses = []
    layouts = []

    for layout in itertools.permutations(range(num_layers)):
        matrix_structure = matrix_cls.from_torch_model(
            sequential_model, layer_order=layout
        )
        aoc = AOCCell(matrix_structure=matrix_structure, **aoc_config)
        aoc_ideal = AOCCell(matrix_structure=matrix_structure, **aoc_config_ideal)

        model_input = aoc.build_aoc_vector_from_input(data)

        output = forward(aoc, model_input)
        output_ideal = forward(aoc_ideal, model_input)

        if output_only:
            output = aoc.get_output_from_aoc_vector(output)
            output_ideal = aoc_ideal.get_output_from_aoc_vector(output_ideal)
        mse = torch.nn.functional.mse_loss(output, output_ideal)

        mses.append(mse.item())
        layouts.append(layout)
        # print(f"Layout: {layout}, MSE: {mse.item()}")

    best_layout = layouts[mses.index(min(mses))]
    layout_id = mses.index(min(mses))
    best_mse = min(mses)
    print(f"Best layout: {best_layout}, MSE: {best_mse}")

    if save_layout:
        matrix_structure = matrix_cls.from_torch_model(
            sequential_model, layer_order=best_layout
        )
        aoc = AOCCell(matrix_structure=matrix_structure, **aoc_config)
        plt.imshow(aoc.matrix.detach().T, cmap="RdBu", vmin=-1, vmax=1)
        plt.colorbar()
        plt.title(f"Best layout: {best_layout}, MSE: {best_mse}")
        plt.savefig("best_layout.png")

    return best_layout, best_mse, layout_id


def compute_aoc_scalings(
    aoc_config: DictConfig,
    aoc_dim: int = 48,
    show_plot: bool = True,
    s2_init: float = 1.0,
    mode: Optional[str] = None,
) -> Tuple[float, float, float]:
    """
    Computes the input, output and beta scaling to match the activation function of AOCCell
    with standard tanh.
    """
    if aoc_config["compensate_weight_distortion"]:
        # Compensation of weight distortion already includes the required scalings
        aoc_config["apply_weight_distortion"] = False

    # Initialize 1-layer identity model
    sequential = torch.nn.Sequential(torch.nn.Linear(aoc_dim, aoc_dim), torch.nn.Tanh())
    matrix_structure = FeedbackAOCModel.from_torch_model(sequential)
    model = AOCCell(matrix_structure=matrix_structure, **aoc_config)

    def aoc_tanh(x, model, positive=True):
        """
        The matrix behaves differently for positive and negative entries,
        so need to look into the behaviour of both cases.
        """
        if positive:
            model.matrix_structure.weights[0].data = torch.eye(aoc_dim)
        else:
            x = -x
            model.matrix_structure.weights[0].data = -torch.eye(aoc_dim)
        return model(x).detach()

    class ScaledTanh(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.s1 = torch.nn.Parameter(torch.ones(1))
            self.s2 = torch.nn.Parameter(s2_init * torch.ones(1))
            self.bias = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return self.s1 * torch.tanh(self.s2 * x) + self.bias

    scaled_tanh = ScaledTanh()
    optimizer = torch.optim.LBFGS(scaled_tanh.parameters())
    data = torch.linspace(-3, 3, 100).view(-1, 1)
    data = data.repeat(1, aoc_dim)

    def closure():
        optimizer.zero_grad()
        pos_loss = torch.nn.functional.mse_loss(
            scaled_tanh(data), aoc_tanh(data, model, positive=True)
        )
        neg_loss = torch.nn.functional.mse_loss(
            scaled_tanh(data), aoc_tanh(data, model, positive=False)
        )

        if mode == "pos":
            loss = pos_loss
        elif mode == "neg":
            loss = neg_loss
        else:
            loss = (pos_loss + neg_loss) / 2

        loss.backward()
        return loss

    optimizer.step(closure)

    s1 = scaled_tanh.s1.item()
    s2 = scaled_tanh.s2.item()
    bias = scaled_tanh.bias.item()

    init_scale = 1 / (s1 * s2)
    input_scaling = 1 / s2
    output_scaling = s2

    print("s_1 ", s1, " s_2 ", s2, " bias ", bias)
    print("Input scaling: x_AOC = 1/s_2 * x = {:.2f} x$".format(input_scaling))
    print("Output scaling: z* = s_2 * z*_AOC = {:.2f} z*_AOC".format(output_scaling))
    print("Scaling AOC matrix: W_AOC = 1/(s_1 * s_2) W = {:.2f} W".format(init_scale))

    layer = torch.nn.Linear(48, 48)
    torch.nn.init.xavier_uniform_(layer.weight)
    factor = layer.weight.abs().max().item()
    print(f"Scaling factor for normalize_matrix=True: {factor}")
    print(
        "Scaling AOC matrix if normalize_matrix=True: W_AOC = {:.2f} W".format(
            factor * init_scale
        )
    )

    if show_plot:
        plt.plot(
            data.mean(-1),
            aoc_tanh(data, model, positive=True).mean(-1),
            label=r"aoc $\sigma$ pos",
        )
        plt.plot(
            data.mean(-1),
            aoc_tanh(data, model, positive=False).mean(-1),
            label=r"aoc $\sigma$ neg",
        )
        plt.plot(
            data.mean(-1),
            scaled_tanh(data).detach().numpy().mean(-1),
            label=r"$s_1 * \tanh(s_2 x) + b$, $s_1 = %.2f$, $s_2 = %.2f$, $b = %.3f$"
            % (s1, s2, bias),
        )
        plt.legend()
        plt.tight_layout()
        plt.savefig("aoc_scaling.png")
        plt.show()

    return input_scaling, output_scaling, init_scale
