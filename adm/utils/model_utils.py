import math

import torch.nn as nn
import torch
import wandb
import itertools

from omegaconf import DictConfig
from diffusers.models.embeddings import Timesteps

from adm.models.aoc.digital_twin.aoc_cell import AOCCell
from adm.models.aoc.digital_twin.structured_model import (
    FeedbackAOCModel,
    FeedforwardAOCModel,
)

from adm.utils.fanning_layer import FanningLayer
from adm.models.aoc.blockmatrix_model import SequentialAsBlockmatrix
from adm.models.aoc.digital_twin.calibrate import optimize_slm_layout
from adm.models.mlp_mixer import sinusoidal_time_embedding


def get_unit_cell(name: str, matrix_structure: dict, args: dict):
    # Build torch model from config
    torch_model = build_sequential_model(matrix_structure["architecture"])

    if matrix_structure["layer_order"] == "best":
        slm_layout, _, layout_id = optimize_slm_layout(
            torch_model, args, model_type=matrix_structure["type"]
        )
    else:
        if isinstance(matrix_structure["layer_order"], int):
            matrix_model = FeedbackAOCModel.from_torch_model(torch_model)
            if matrix_structure["type"] == "feedback":
                slm_layout = list(
                    itertools.permutations(range(len(matrix_model.weights)))
                )[matrix_structure["layer_order"]]
            elif matrix_structure["type"] == "feedforward":
                slm_layout = list(
                    itertools.permutations(range(len(matrix_model.weights) + 1))
                )[matrix_structure["layer_order"]]
            layout_id = matrix_structure["layer_order"]
        else:
            slm_layout = matrix_structure["layer_order"]
            layout_id = -1  # not optimized

    wandb.summary["slm_layout"] = tuple(slm_layout)
    wandb.summary["layout_id"] = layout_id

    # Compatibility with old runs
    if "type " not in matrix_structure:
        matrix_structure["type"] = "feedback"

    # Build 1 layer blockmatrix equivalent to multi-layer `torch_model`
    if matrix_structure["type"] == "feedback":
        matrix_structure = FeedbackAOCModel.from_torch_model(
            torch_model, layer_order=slm_layout
        )
    elif matrix_structure["type"] == "feedforward":
        matrix_structure = FeedforwardAOCModel.from_torch_model(
            torch_model, layer_order=slm_layout
        )
    else:
        raise ValueError("Invalid `type` for matrix_structure specified.")

    # Build unit cell
    if name == "AOCCell":
        # Digital twin of the AOC hardware
        return AOCCell(matrix_structure=matrix_structure, **args)
    elif name == "SequentialAsBlockmatrix":
        # Mimics AOC operation but without DT non-idealities
        return SequentialAsBlockmatrix(matrix_structure=matrix_structure, **args)
    elif name == "TorchModel":
        return torch_model
    else:
        raise NotImplementedError(f"Unit cell {name} not implemented.")


def build_sequential_model(config: list[dict]):
    """
    Takes list of layers and builds a torch sequential model.
    """
    if config is None:
        return nn.Identity()

    layers = []
    for layer in config:
        name, args = list(layer.items())[0]
        if name == "FanningLayer":
            layers.append(FanningLayer(**args))
        elif isinstance(args, dict) or isinstance(args, DictConfig):
            layers.append(eval(f"nn.{name}(**{args})"))
        else:
            layers.append(eval(f"nn.{name}()"))
    return nn.Sequential(*layers)


def get_time_embedding(embedding_type: str, embedding_dim: int):
    # Init time embedding as previously as if part of input_projection
    if embedding_type == "learned":
        time_embedding = nn.Parameter(torch.empty(1, embedding_dim, requires_grad=True))
        nn.init.kaiming_uniform_(time_embedding, a=math.sqrt(5))
    elif embedding_type == "ones":
        time_embedding = nn.Parameter(
            torch.ones(1, embedding_dim, requires_grad=False) * 0.1
        )
    elif embedding_type == "embedding":
        # time embedding from diffusers
        time_embedding = Timesteps(embedding_dim, True, 0)
    elif embedding_type == "debug":
        time_embedding = nn.Parameter(
            torch.tensor([0, 0, 1] + [0] * (embedding_dim - 3)),
            requires_grad=False,
        )
    elif embedding_type == "concat":
        time_embedding = nn.Parameter(torch.zeros(1), requires_grad=False)
    elif embedding_type == "sinusoidal_mlp":
        time_embedding = SinusoidalMLPTimeEmbedding(embedding_dim=8, dim=embedding_dim)
        return time_embedding
    else:
        raise NotImplementedError(
            f"Time embedding type {embedding_type} not implemented yet."
        )

    # Naive time embeddings are just vectors multiplied with the time step
    return time_embedding


# class NaiveTimeEmbedding(nn.Module):
#     def __init__(self, embedding: torch.nn.Parameter):
#         super().__init__()
#         self.embedding = embedding

#     def forward(self, t: torch.Tensor) -> torch.Tensor:
#         """
#         t: (B,) float tensor with time steps in [0, 1]
#         returns: (B, dim) time embedding
#         """
#         return t.reshape(-1, 1) * self.embedding  # (B, dim)


class SinusoidalMLPTimeEmbedding(nn.Module):
    def __init__(self, embedding_dim: int, dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(embedding_dim, dim * 4),
            nn.Tanh(),
            nn.Linear(dim * 4, dim),
            nn.Tanh(),  # Keep output in correct range for AOC
        )

        # Xavier init
        nn.init.xavier_uniform_(self.time_mlp[0].weight)
        nn.init.zeros_(self.time_mlp[0].bias)
        nn.init.xavier_uniform_(self.time_mlp[2].weight)
        nn.init.zeros_(self.time_mlp[2].bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        t: (B,) float tensor with time steps in [0, 1]
        returns: (B, dim) time embedding
        """
        t_emb_raw = sinusoidal_time_embedding(
            t.reshape(-1), self.embedding_dim
        )  # (B, time_embed_dim)
        t_emb = self.time_mlp(t_emb_raw)  # (B, dim)
        return t_emb

