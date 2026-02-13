import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusers.models.modeling_utils import ModelMixin
from diffusers.configuration_utils import ConfigMixin, register_to_config


# ---------------------------------------------------------
# Sinusoidal time embedding (standard diffusion-style)
# ---------------------------------------------------------


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """
    t: (B,) scalar timesteps (float or int)
    returns: (B, dim) sinusoidal embedding
    """
    device = t.device
    half_dim = dim // 2
    if half_dim == 0:
        return t.unsqueeze(-1)

    # frequencies
    freqs = torch.exp(
        -math.log(1e4)
        * torch.arange(0, half_dim, device=device, dtype=t.dtype)
        / max(half_dim - 1, 1)
    )  # (half_dim,)

    # outer product: (B, 1) * (1, half_dim) -> (B, half_dim)
    args = t.unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, 2*half_dim)

    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb  # (B, dim)


# ---------------------------------------------------------
# Residual MLP block with time conditioning
# ---------------------------------------------------------


class ResMLPBlock(nn.Module):
    """
    Simple residual MLP block:
        x -> LN(x) -> (optionally add time) -> Linear -> GELU -> Linear -> + skip

    - x has shape (B, D)
    - t_emb has shape (B, D) (already projected into model dim)
    """

    def __init__(self, dim: int, hidden_dim: int, digital_twin: bool):
        super().__init__()
        self.ln = nn.Identity() if digital_twin else nn.LayerNorm(dim)
        self.act = nn.Tanh() if digital_twin else nn.GELU()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """
        x: (B, D)
        t_emb: (B, D)  time embedding in same dim as x
        """
        # Layer norm, add time conditioning, then MLP
        h = self.ln(x)
        if t_emb is not None:
            h = h + t_emb  # broadcasted add (B, D)

        h = self.fc1(h)
        h = self.act(h)
        h = self.fc2(h)

        return x + h  # residual connection


# ---------------------------------------------------------
# Full MLP backbone for diffusion (ResNet-style MLP)
# ---------------------------------------------------------


class ResnetMLP(ModelMixin, ConfigMixin):
    """
    ResNet-style MLP backbone for diffusion on images.

    - Flattens the image: (B, C, H, W) -> (B, D)
    - Projects to a hidden dimension
    - Applies several residual MLP blocks, each with time conditioning
    - Projects back to (B, C, H, W)

    This can be used as ε-theta(x_t, t).
    """

    @register_to_config
    def __init__(
        self,
        # image_size: int = 32,
        # in_channels: int = 3,
        input_shape: list,
        model_dim: int = 2048,
        depth: int = 8,
        time_embed_dim: int = 256,
        mlp_hidden_factor: float = 4.0,
        digital_twin: bool = True,
    ):
        super().__init__()
        self.image_size = input_shape[2]
        self.in_channels = input_shape[0]

        self.input_dim = input_shape[0] * input_shape[1] * input_shape[2]
        self.model_dim = model_dim
        self.time_embed_dim = time_embed_dim

        # Input projection: flatten image -> model_dim
        self.in_proj = nn.Linear(self.input_dim, model_dim)

        # Time embedding: sinusoidal -> MLP -> (B, model_dim)
        # Time embedding can be pre-computed in digital, here don't need to use tanh act
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim * 4),
            nn.GELU(),
            nn.Linear(time_embed_dim * 4, model_dim),
        )

        # Residual MLP blocks
        hidden_dim = int(model_dim * mlp_hidden_factor)
        self.blocks = nn.ModuleList(
            [ResMLPBlock(model_dim, hidden_dim, digital_twin) for _ in range(depth)]
        )

        # Output projection: model_dim -> flattened image
        self.out_proj = nn.Linear(model_dim, self.input_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W) noisy image
        t: (B,) timesteps (float or int)
        returns: (B, C, H, W) predicted noise ε
        """
        B, C, H, W = x.shape
        assert C == self.in_channels
        assert H == self.image_size and W == self.image_size

        # Flatten
        x_flat = x.view(B, -1)  # (B, D)

        # Project to model dim
        h = self.in_proj(x_flat)  # (B, model_dim)

        # Time embedding
        t_emb_raw = sinusoidal_time_embedding(
            t, self.time_embed_dim
        )  # (B, time_embed_dim)
        t_emb = self.time_mlp(t_emb_raw)  # (B, model_dim)

        # Residual MLP blocks
        for block in self.blocks:
            h = block(h, t_emb)

        # Project back to pixel space and reshape
        out_flat = self.out_proj(h)  # (B, D)
        out = out_flat.view(B, C, H, W)  # (B, C, H, W)

        return out
