from typing import Optional, Union, List, Any, Dict, Tuple
import math
import torch.nn as nn
import torch
from omegaconf import DictConfig
import copy
import numpy as np

from diffusers.models.modeling_utils import ModelMixin
from diffusers.configuration_utils import ConfigMixin, register_to_config

from adm.models.aoc.digital_twin.aoc_cell import AOCCell, SignalSaturation48

from adm.utils.model_utils import (
    build_sequential_model,
    get_unit_cell,
    get_time_embedding,
)


class DigitalTwin(ModelMixin, ConfigMixin):
    """
    Wrapper around AOCCell to add additional parameters and operations.
    This is used exclusively for non-DEQ AOC models; refer to DigitalTwinDEQ for DEQ models.
    """

    @register_to_config
    def __init__(
        self,
        input_shape: Union[Tuple[int], torch.Size],
        input_scale_init: float,
        train_input_scale: bool,
        output_scale_init: float,
        train_output_scale: bool,
        tanh_offset: float,
        aoc_dim: int,
        symmetric_matrix: bool,
        time_embedding: str,
        unit_cell: DictConfig,
        input_projection: DictConfig,
        output_projection: DictConfig,
        self_iters: int,
        xavier_init: bool,
        apply_output_saturation: bool = False,
        # mask_time_embedding: bool,
        # These values are specific to a trained model so need to save them in the config.
        analog_noise_std: Optional[float] = None,
        num_train_timesteps: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        **kwargs,
    ):
        """
        Digital Twin model.

        Args:
            input_shape (Union[Tuple[int], torch.Size]): Shape of the input tensor.
            alpha_aoc_init (float): Initial value for alpha in AOCCell.
            train_alpha (bool): Whether to train alpha.
            input_scale_init (float): Initial value for input scaling.
            train_input_scale (bool): Whether to train input scaling.
            output_scale_init (float): Initial value for output scaling.
            train_output_scale (bool): Whether to train output scaling.
            aoc_dim (int): Dimension of the AOCCell.
            symmetric_matrix (bool): Whether the matrix in AOCCell is symmetric.
            time_embedding (str): Type of time embedding to use.
            jac_reg (float): Jacobian regularization.
            unit_cell (DictConfig): Configuration for the AOCCell.
            input_projection (DictConfig): Configuration for the input projection.
            output_projection (DictConfig): Configuration for the output projection.
            analog_noise_std (Optional[float], optional): Standard deviation of the analog noise. Defaults to None.
            num_train_timesteps (Optional[int], optional): Number of timesteps during training. Defaults to None.
            num_inference_steps (Optional[int], optional): Number of inference steps. Defaults to None.
        """
        super().__init__()

        # Init unit cell and DEQ; trailing underscores to avoid conflicts with dumb HF ConfigMixin
        self.unit_cell_ = get_unit_cell(**self.config.unit_cell)
        self.input_projection_ = build_sequential_model(self.config.input_projection)
        self.output_projection_ = build_sequential_model(self.config.output_projection)
        self.time_embedding_ = get_time_embedding(
            self.config.time_embedding, self.config.aoc_dim
        )

        if self_iters == "auto":
            self_iters = len(self.unit_cell_.matrix_structure.weights)
            self.register_to_config(self_iters=self_iters)

        if xavier_init:
            # Init all weights with xavier (supposed to work better for tanh)
            self._xavier_init()

        self._apply_output_saturation = apply_output_saturation
        # self.final_saturation = SignalSaturation48(
        #         self.unit_cell_.hardware_parameters.saturation
        #     ).to("cuda")

        # Mask to not apply the time embedding to the output dimensions etc.
        # self.output_mask = nn.Parameter(torch.ones(1, self.config.aoc_dim), requires_grad=False)
        # in_out_dim = self.unit_cell_.matrix_structure.read_in_out_positions
        # self.output_mask[:, in_out_dim[0] : in_out_dim[1]] = 0

        # Set input and output scaling
        self.in_scaling = nn.Parameter(
            torch.ones(1) * float(self.config.input_scale_init),
            requires_grad=self.config.train_input_scale,
        )

        self.out_scaling = nn.Parameter(
            torch.ones(1) * float(self.config.output_scale_init),
            requires_grad=self.config.train_output_scale,
        )

        # Kept only for backwards compatibility, there should only be one alpha which is hold by the unit cell
        self.alpha = torch.nn.Parameter(torch.tensor(0.0), requires_grad=False)

        assert tanh_offset == 0, "Tanh offset is correctly implemented, set to 0."
        self.tanh_offset = torch.tensor(tanh_offset)
        self.output_errors = None

        # Flags
        self.is_pretrain = False
        self.solver_stats = None

    def input_processing(self, x):
        # Input processing
        x_input = x * self.in_scaling

        if self.config.input_projection is not None:
            x_input = self.input_projection_(x_input)
        else:
            x_input = self.flatten_and_pad(x_input)

        if isinstance(self.unit_cell_, AOCCell):
            # Scaling for relaxed fixed point models (other scalings done in `get_relaxed_fp_model`)
            if self.unit_cell_.alpha is not None:
                alpha = self.unit_cell_.alpha
                if self.unit_cell_.new_closed_loop_correction:
                    alpha = alpha * self.unit_cell_.closed_loop_params.corr_alpha
                x_input = x_input * (1 - alpha)
        return x_input

    def forward(
        self, z, t, conditioning=None, self_iters=None, dt=None, explicit=False
    ):
        if isinstance(self.time_embedding_, torch.nn.Module):
            # If time embedding is a module (e.g. sinusoidal MLP), pass t as input
            t_emb = self.time_embedding_(t.reshape(-1, 1)) * self.in_scaling
        else:
            # Time embedding is just t * learned_vec for naive embeddings
            t_emb = t.reshape(-1, 1) * self.time_embedding_ * self.in_scaling

        # t_emb = t * self.in_scaling
        # t_input = t_input.reshape(-1, 1)

        inp = conditioning.clone()

        # if dt and not self.train:
        #     unit_cell, time_embedding = self.get_scaled_unit_cell_and_time_embedding(dt)
        # else:
        #     unit_cell = self.unit_cell_
        #     time_embedding = self.time_embedding_

        # if self.config.mask_time_embedding:
        #     # Mask the time embedding to not be applied to the output dimensions. Otherwise the model needs to compensate it in the output
        #     time_embedding = self.time_embedding_ * self.output_mask

        if conditioning is not None:
            conditioning = self.input_processing(conditioning)
        else:
            conditioning = torch.zeros(1, self.config.aoc_dim).to(z.device)
        conditioning = conditioning + t_emb  # self.time_embedding_(t_input)
        # Add the fitted tanh offset to the conditioning to center the tanh about 0, importantly this has to happen after input scaling
        conditioning = conditioning - self.tanh_offset

        if self.training or explicit:
            # During training/explicit eval we don't have a fixed-point search and should not mess with z0
            z = self.input_processing(z)
        else:
            # During inference we need to search for the fixed point which should be indep. of z0
            z = conditioning.clone()
            if isinstance(self.unit_cell_, AOCCell):
                z = self.apply_aoc_initialization(z)

        if self_iters is None:
            self_iters = self.config.self_iters

        trace = []
        ind_trace = []
        z_initial = z.clone().detach()
        trajectory = [z]
        for _ in range(self_iters):
            z_old = z.clone().detach()
            z = self.unit_cell_(
                z=z,
                x=conditioning,
            )

            if self.config.analog_noise_std:
                # Add analog noise to iterate; need to adapt FP solve conditions
                z = z + torch.randn_like(z) * self.config.analog_noise_std

            if self.output_errors is not None:
                # Add deterministic error to iterate
                z = z + self.output_errors.to(z.device)

            trajectory.append(z)
            trace.append((z - z_old).abs().mean().item())
            ind_trace.append((z - z_old)[:100].abs().detach().cpu().numpy())

        if self._apply_output_saturation:
            saturation = SignalSaturation48(
                self.unit_cell_.hardware_parameters.saturation
            ).to("cuda")
            z = saturation(z)

        fixed_point = z.clone().detach()
        z = self.output_processing(z)

        count_tanh_range = analyse_activations(trajectory)

        self.solver_stats = {
            "trace": trace,
            "trajectory": trajectory,
            "tanh_count": count_tanh_range,
            "deq_inj_total": conditioning + self.unit_cell_.bias,
            # used for export
            "input": inp,
            "input_w_time": conditioning,
            "fixed_point": fixed_point,
            "initial_state": z_initial,
            "output": z,
            # debugging
            "ind_trace": ind_trace,
        }

        return z

    def output_processing(self, x):
        if self.config.output_projection is not None:
            x_out = self.output_projection_(x)
        else:
            x_out = self.unpad_and_unflatten(x)

        # Scale output from AOCCell scale to output scale
        output = x_out * self.out_scaling
        return output

    def get_scaled_unit_cell_and_time_embedding(self, dt):
        """
        The Euler stepsize can be controlled at inference time by scaling i) only the last layer of the model
        and ii) the bias output components iii) the time embedding output components with dt
        """
        unit_cell = copy.deepcopy(self.unit_cell_)
        unit_cell.matrix_structure.weights[-1].data = (
            unit_cell.matrix_structure.weights[-1] * dt
        )
        if unit_cell.bias is not None:
            unit_cell.matrix_structure.biases[-1].data = (
                unit_cell.matrix_structure.biases[-1] * dt
            )
        if self.time_embedding_ is not None:
            time_embedding = torch.where(
                self.output_mask, self.time_embedding_, self.time_embedding_ * dt
            )
        return unit_cell, time_embedding

    def apply_aoc_initialization(self, z_0):
        """
        In AOC the inital condition gets modified as the first loop is just with the bias.
        """
        z_0 = self.unit_cell_.build_aoc_vector_from_input(z_0)
        z_0 += self.unit_cell_.bias if self.unit_cell_.bias is not None else 0
        z_0 = torch.clip(
            z_0,
            self.unit_cell_.hardware_parameters.deq_input_min_max[0],
            self.unit_cell_.hardware_parameters.deq_input_min_max[1],
        )
        return z_0

    def flatten_and_pad(self, x):
        """
        Flatten input to vector and pad with zeros to match AOC dimension.
        """
        bs = x.shape[0]
        x = x.reshape(bs, -1)
        padded_input = self.unit_cell_.build_aoc_vector_from_input(x)
        return padded_input

    def unpad_and_unflatten(self, x):
        """
        Remove padding dimensions and reshape to data shape.
        """
        x = self.unit_cell_.get_output_from_aoc_vector(x)
        return x.reshape(-1, *self.config.input_shape)

    def _xavier_init(self):
        for w in self.unit_cell_.matrix_structure.weights:
            nn.init.xavier_uniform_(w)

        for b in self.unit_cell_.matrix_structure.biases:
            nn.init.zeros_(b)

        if self.config.input_projection is not None:
            for w in self.input_projection_.modules():
                if isinstance(w, nn.Linear):
                    nn.init.xavier_uniform_(w.weight)
                    nn.init.zeros_(w.bias)

        if self.config.output_projection is not None:
            for w in self.output_projection_.modules():
                if isinstance(w, nn.Linear):
                    nn.init.xavier_uniform_(w.weight)
                    nn.init.zeros_(w.bias)

        if self.config.time_embedding == "learned":
            nn.init.zeros_(self.time_embedding_)


class LatentDigitalTwinWeightTied(DigitalTwin):
    def __init__(self, vae_model, **kwargs):
        super().__init__(**kwargs)
        self.vae = vae_model  # cannot be named vae as it is already part of self.config due to register_to_config call

    def encode(self, x):
        q_z_x = self.vae.encode(x)
        z = self.vae.reparameterize(q_z_x)
        return z

    def decode(self, z):
        assert self.vae is not None, "VAE model must be set to use decode."
        return self.vae.decode(z)

    def reattach_vae(self, vae):
        self.vae = vae
        assert (
            vae.config.z_dim == self.config.aoc_dim
        ), "Trying to attach incompatible VAE. VAE z_dim must match aoc_dim."
        # Set the correct input shape again
        self.register_to_config(input_shape=(self.config.aoc_dim,))


def analyse_activations(trajectory: List[torch.Tensor]) -> Dict[str, Any]:
    count_tanh_range = {
        "sat_left": [],
        "nonlin_left": [],
        "center": [],
        "nonlin_right": [],
        "sat_right": [],
    }

    center_range = (-0.2, 0.2)
    sat_left_max = -0.5
    sat_right_min = 0.5

    for z in trajectory:
        count_tanh_range["sat_left"].append(
            (z < sat_left_max).sum(dim=1).float().cpu().numpy()
        )
        count_tanh_range["nonlin_left"].append(
            ((z >= sat_left_max) & (z < center_range[0]))
            .sum(dim=1)
            .float()
            .cpu()
            .numpy()
        )
        count_tanh_range["center"].append(
            ((z >= center_range[0]) & (z < center_range[1]))
            .sum(dim=1)
            .float()
            .cpu()
            .numpy()
        )
        count_tanh_range["nonlin_right"].append(
            ((z >= center_range[1]) & (z < sat_right_min))
            .sum(dim=1)
            .float()
            .cpu()
            .numpy()
        )
        count_tanh_range["sat_right"].append(
            (z >= sat_right_min).sum(dim=1).float().cpu().numpy()
        )
    assert np.allclose(
        count_tanh_range["sat_left"][-1].mean()  # mean over batch dimension
        + count_tanh_range["nonlin_left"][-1].mean()
        + count_tanh_range["center"][-1].mean()
        + count_tanh_range["nonlin_right"][-1].mean()
        + count_tanh_range["sat_right"][-1].mean(),
        z.shape[1],
        rtol=1e-2,
    ), "Tanh range counts do not sum up to AOC dim (on average over the batch dimension)."

    return count_tanh_range
