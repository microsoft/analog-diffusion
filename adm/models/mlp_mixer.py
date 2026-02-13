import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusers.models.modeling_utils import ModelMixin
from diffusers.configuration_utils import ConfigMixin, register_to_config


# ---------------------------------------------------------
# Sinusoidal time embedding (like in DDPM/Transformer)
# ---------------------------------------------------------


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """
    t: (B,) scalar timesteps (can be in [0,1] or discrete indices cast to float)
    returns: (B, dim) sinusoidal embedding
    """
    device = t.device
    half_dim = dim // 2
    if half_dim == 0:
        return t.unsqueeze(-1)

    # exp(-log(1e4) * i / (half_dim-1))  for i in [0, half_dim)
    freqs = torch.exp(
        -math.log(1e4)
        * torch.arange(0, half_dim, device=device, dtype=t.dtype)
        / max(half_dim - 1, 1)
    )
    # (B, half_dim)
    args = t.unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, 2*half_dim)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb  # (B, dim)


# ---------------------------------------------------------
# 2D Fourier positional encoding for patch positions
# ---------------------------------------------------------


class FourierPositionalEncoding2D(nn.Module):
    """
    Fixed 2D Fourier features for a grid of size (H_p, W_p),
    projected to `dim_out`.
    """

    def __init__(self, grid_size, num_bands: int, dim_out: int):
        super().__init__()
        self.H, self.W = grid_size

        # Create normalized 2D coordinates in [-1, 1]
        y, x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, self.H),
            torch.linspace(-1.0, 1.0, self.W),
            indexing="ij",
        )
        # coords: (H, W, 2) with (x, y)
        coords = torch.stack([x, y], dim=-1)

        # Frequency bands (e.g. 2^k)
        freq_bands = 2.0 ** torch.linspace(0.0, num_bands - 1, num_bands)

        feats = [coords]  # include raw (x,y)
        for f in freq_bands:
            for fn in (torch.sin, torch.cos):
                feats.append(fn(coords * f * math.pi))

        # feats: list of (H, W, something); concat on last dim
        pos = torch.cat(feats, dim=-1)  # (H, W, C_pos)
        pos = pos.view(self.H * self.W, -1)  # (N, C_pos)

        self.register_buffer("pos_raw", pos, persistent=False)
        self.proj = nn.Linear(pos.shape[-1], dim_out)

    def forward(self) -> torch.Tensor:
        """
        returns: (1, N, dim_out) where N = H*W
        """
        pos = self.proj(self.pos_raw)  # (N, dim_out)
        return pos.unsqueeze(0)  # (1, N, dim_out)


# ---------------------------------------------------------
# MLP-Mixer style block: token and channel mixing
# ---------------------------------------------------------


class MixerBlock(nn.Module):
    def __init__(
        self,
        num_patches: int,
        dim: int,
        expansion_factor: float = 2.0,
        digital_twin: bool = True,
    ):
        super().__init__()
        token_hidden = int(num_patches * expansion_factor)
        channel_hidden = int(dim * expansion_factor)

        # Token mixing: operates over the patch dimension
        act = nn.Tanh() if digital_twin else nn.GELU()
        self.token_mlp = nn.Sequential(
            nn.Linear(num_patches, token_hidden),
            act,
            nn.Linear(token_hidden, num_patches),
        )

        # Channel mixing: operates over the feature/channel dimension
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, channel_hidden),
            act,
            nn.Linear(channel_hidden, dim),
        )

        self.ln1 = nn.Identity() if digital_twin else nn.LayerNorm(dim)
        self.ln2 = nn.Identity() if digital_twin else nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N, dim)
        t_emb: (B, dim)
        """
        # Simple additive time conditioning inside each block
        if t_emb is not None:
            x = x + t_emb.unsqueeze(1)  # (B, 1, dim) broadcast over N

        # Token mixing
        y = self.ln1(x)
        y = y.transpose(1, 2)  # (B, dim, N)
        y = self.token_mlp(y)  # (B, dim, N)
        y = y.transpose(1, 2)  # (B, N, dim)
        x = x + y

        # Channel mixing
        y = self.ln2(x)
        y = self.channel_mlp(y)  # (B, N, dim)
        x = x + y

        return x


# ---------------------------------------------------------
# Full MLP diffusion U-net replacement (score network)
# ---------------------------------------------------------


class MLPMixer(ModelMixin, ConfigMixin):
    """
    Minimal MLP-based diffusion model for 32x32 RGB images.

    - Patchify with 4x4 patches.
    - MLP-Mixer backbone over patch tokens.
    - Sinusoidal time embedding + MLP conditioning.
    - Predicts noise ε with same shape as input x.
    """

    @register_to_config
    def __init__(
        self,
        input_shape: list,
        patch_size: int = 4,
        dim: int = 512,
        depth: int = 16,
        time_embed_dim: int = 256,
        num_pos_bands: int = 6,
        expansion_factor: float = 2.0,
        digital_twin: bool = True,
    ):
        super().__init__()

        self.image_size = input_shape[1]
        self.patch_size = patch_size
        self.in_channels = input_shape[0]

        assert (
            self.image_size % patch_size == 0
        ), "image_size must be divisible by patch_size"

        self.patch_dim = self.in_channels * patch_size * patch_size
        self.num_patches = (self.image_size // patch_size) ** 2
        self.time_embed_dim = time_embed_dim

        # Linear patch embedding
        self.patch_embed = nn.Linear(self.patch_dim, dim)

        # 2D Fourier positional encoding over patch grid
        grid_size = (self.image_size // patch_size, self.image_size // patch_size)
        self.pos_encoding = FourierPositionalEncoding2D(
            grid_size=grid_size,
            num_bands=num_pos_bands,
            dim_out=dim,
        )

        # Time embedding MLP: sinusoidal -> MLP -> (B, dim)
        # Time embedding can be pre-computed in digital, here don't need to use tanh act
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim * 4),
            nn.GELU(),
            nn.Linear(time_embed_dim * 4, dim),
        )

        # Mixer backbone
        self.blocks = nn.ModuleList(
            [
                MixerBlock(
                    self.num_patches,
                    dim,
                    expansion_factor=expansion_factor,
                    digital_twin=digital_twin,
                )
                for _ in range(depth)
            ]
        )

        # Project back to patch pixels and unpatchify
        self.out_proj = nn.Linear(dim, self.patch_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W)  input noisy image
        t: (B,)          scalar timesteps (float)
        returns: (B, C, H, W) predicted noise ε
        """
        B, C, H, W = x.shape
        assert C == self.in_channels
        assert H == self.image_size and W == self.image_size

        # -------------------------------------------------
        # Patchify: (B, C, H, W) -> (B, N, patch_dim)
        # -------------------------------------------------
        patches = F.unfold(
            x, kernel_size=self.patch_size, stride=self.patch_size
        )  # (B, patch_dim, N)
        patches = patches.transpose(1, 2)  # (B, N, patch_dim)

        # Patch embedding
        tokens = self.patch_embed(patches)  # (B, N, dim)

        # Add 2D positional encodings
        pos = self.pos_encoding()  # (1, N, dim)
        tokens = tokens + pos.to(tokens.dtype).to(tokens.device)

        # Time embedding
        t_emb_raw = sinusoidal_time_embedding(
            t, self.time_embed_dim
        )  # (B, time_embed_dim)
        t_emb = self.time_mlp(t_emb_raw)  # (B, dim)

        # Mixer blocks
        x_tokens = tokens
        for block in self.blocks:
            x_tokens = block(x_tokens, t_emb)

        # Project tokens back to pixel patches
        patch_out = self.out_proj(x_tokens)  # (B, N, patch_dim)
        patch_out = patch_out.transpose(1, 2)  # (B, patch_dim, N)

        # Unpatchify: (B, patch_dim, N) -> (B, C, H, W)
        x_out = F.fold(
            patch_out,
            output_size=(H, W),
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

        return x_out  # predicted noise ε


class MLPMixerNew(MLPMixer):
    """
    Alias for MLPMixerNew for backward compatibility.
    Mixer new scales timesteps to [0,1000] whereas MLPMixer used [0,1].
    """

    pass
