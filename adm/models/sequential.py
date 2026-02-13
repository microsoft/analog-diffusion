"""
Wrapper around torch.nn.Sequential to make use of all the Huggingface utilities
such as `from_pretrained`, `save_pretrained`, and `push_to_hub`.
"""

from typing import Optional, Union, List, Any, Dict, Tuple
import math
import copy

import torch.nn as nn
import torch

from diffusers.models.modeling_utils import ModelMixin
from diffusers.configuration_utils import ConfigMixin, register_to_config

from adm.models.dit import TimestepEmbedder
from adm.utils.model_utils import build_sequential_model


class Sequential(ModelMixin, ConfigMixin):
    @register_to_config
    def __init__(self, architecture, input_shape, xavier_init=True):
        """
        Sequential model wrapper.
        :param architecture: List of dicts, each dict contains a layer name and its arguments.
        """
        super().__init__()
        self.model = build_sequential_model(architecture)

        if xavier_init:
            self._xavier_init()

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the sequential model.
        :param x: Input tensor.
        :param t: Time tensor, used for conditioning.
        :return: Output tensor.
        """
        shape = x.shape
        bs = shape[0]

        t = t.reshape(-1, 1)
        if len(t) == 1:
            t = t.repeat(bs, 1)
        x = x.reshape(bs, -1)
        x = torch.concat([x, t], dim=-1)  # * self.input_scale
        return self.model(x).reshape(shape)

    def _xavier_init(self):
        for w in self.model.modules():
            if isinstance(w, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(w.weight)
                torch.nn.init.zeros_(w.bias)


class DigitalTwin(Sequential):
    def __init__(self, hidden_units: List, input_shape: List):
        """
        Sequential model wrapper for Latent Digital Twin models.
        """
        self.hidden_units = hidden_units

        architecture = []
        # product of input_shape
        input_dim = 1
        for dim in input_shape:
            input_dim *= dim

        # + 1 for time
        units = [input_dim + 1] + hidden_units + [input_dim]
        self.layer_shapes = units

        for i in range(len(units) - 1):
            architecture.append(
                {"Linear": {"in_features": units[i], "out_features": units[i + 1]}}
            )
            if i < len(units) - 2:
                architecture.append({"Tanh": {}})

        super().__init__(architecture, input_shape)


class DigitalTwinResidual(ModelMixin, ConfigMixin):

    @register_to_config
    def __init__(self, hidden_units: List, input_shape: List):
        """
        Sequential model wrapper for Latent Digital Twin models.
        """
        super().__init__()
        self.hidden_units = hidden_units
        self.input_shape = input_shape
        self.activation = torch.nn.SiLU()  # torch.nn.Tanh()

        self.model = torch.nn.ModuleList()
        # product of input_shape
        input_dim = 1
        for dim in input_shape:
            input_dim *= dim

        units = [input_dim] + hidden_units + [input_dim]
        self.layer_shapes = units

        for i in range(len(units) - 1):
            self.model.append(torch.nn.Linear(units[i], units[i + 1]))
            # if i < len(units) - 2:
            #     architecture.append({"Tanh": {}})

        self.t_embedder = TimestepEmbedder(self.layer_shapes[0])
        self._xavier_init()
        self.alpha = torch.nn.Parameter(torch.tensor(1.0), requires_grad=True)

    def _xavier_init(self):
        for w in self.model.modules():
            if isinstance(w, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(w.weight)
                torch.nn.init.zeros_(w.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the sequential model with residual connections.
        :param x: Input tensor.
        :param t: Time tensor, used for conditioning.
        :return: Output tensor.
        """
        shape = x.shape
        bs = shape[0]
        x = x.reshape(bs, -1)

        if t.dim() == 0:
            # repeat scalar timestep for all batch elements. required for consistency with time embedding function
            t = t.repeat(x.shape[0])
        t = self.t_embedder(t)

        x = x + t

        for i, layer in enumerate(self.model):
            out = layer(x)
            if i < len(self.model) - 1:
                out = self.activation(out)
            x = self.alpha * x + out

        x = x.reshape(shape)
        return x
