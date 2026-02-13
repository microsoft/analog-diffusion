import math
from typing import Dict

import torch
import torch.nn as nn
from diffusers import UNet2DModel, AutoencoderKL

# =============================================================================
# EMA (Exponential Moving Average)
# =============================================================================


class EMA:
    """
    Exponential Moving Average of model parameters.

    Maintains a shadow copy of model parameters that is updated as:
        shadow = decay * shadow + (1 - decay) * param

    This smoothed version typically produces better samples than the raw trained weights.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        """
        Args:
            model: The model to track
            decay: EMA decay rate (higher = slower updates, more smoothing)
        """
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}

        # Initialize shadow parameters as a copy of model parameters
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        """Update shadow parameters with current model parameters."""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name] = (
                    self.decay * self.shadow[name] + (1 - self.decay) * param.data
                )

    def apply_shadow(self, model: torch.nn.Module) -> None:
        """Replace model parameters with shadow (EMA) parameters."""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self, model: torch.nn.Module) -> None:
        """Restore original model parameters from backup."""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name]
        self.backup = {}

    def state_dict(self) -> dict:
        """Return EMA state for checkpointing."""
        return {
            "decay": self.decay,
            "shadow": self.shadow,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Load EMA state from checkpoint."""
        self.decay = state_dict["decay"]
        self.shadow = state_dict["shadow"]


# =============================================================================
# Optimizer Parameter Groups
# =============================================================================


def get_param_groups(model: nn.Module, weight_decay: float) -> list:
    """
    Separate model parameters into weight decay and no weight decay groups.

    For DiT models only:
    - No weight decay for biases
    - No weight decay for LayerNorm parameters
    - No weight decay for positional embeddings
    - No weight decay for timestep embeddings (important for small datasets)

    For UNet and other models, returns all parameters with weight decay.

    Args:
        model: The model to get parameter groups from
        weight_decay: Weight decay value for applicable parameters

    Returns:
        List of parameter group dicts for optimizer
    """
    # Only apply special handling for DiT and Mixer models
    is_dit = hasattr(model, "dit")
    is_mixer = hasattr(model, "mixer")

    if not is_dit and not is_mixer:
        # UNet and other models: standard weight decay on all params
        return [{"params": model.parameters(), "weight_decay": weight_decay}]

    # DiT/Mixer: exclude biases, LayerNorm, pos_embed, and timestep embeddings
    decay = []
    no_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # No decay for: biases, LayerNorm, positional embeddings, and timestep embeddings
        if (
            name.endswith(".bias")
            or "norm" in name.lower()
            or "pos_embed" in name
            or "t_embedder" in name
        ):
            no_decay.append(param)
        else:
            decay.append(param)

    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


# =============================================================================
# Diffusion Transformer (DiT) Architecture
# =============================================================================


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Apply adaptive layer norm modulation."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    Uses sinusoidal positional embeddings followed by an MLP.
    """

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(
        t: torch.Tensor, dim: int, max_period: int = 10000
    ) -> torch.Tensor:
        """
        Create sinusoidal timestep embeddings.

        Args:
            t: 1D tensor of timesteps (batch_size,)
            dim: Dimension of the embeddings
            max_period: Controls the minimum frequency of the embeddings

        Returns:
            Tensor of shape (batch_size, dim)
        """
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class PatchEmbed(nn.Module):
    """
    2D Image to Patch Embedding.
    Converts spatial latent tensor to sequence of patch embeddings.
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 2,
        in_channels: int = 4,
        embed_dim: int = 768,
        bias: bool = True,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) latent tensor

        Returns:
            (B, num_patches, embed_dim) patch embeddings
        """
        x = self.proj(x)  # (B, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x


class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm conditioning.
    Uses pre-norm architecture with modulated LayerNorm.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, hidden_size),
            nn.Dropout(dropout),
        )

        # AdaLN-Zero modulation: 6 parameters (shift1, scale1, gate1, shift2, scale2, gate2)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, D) input sequence
            c: (B, D) conditioning embedding (timestep)

        Returns:
            (B, N, D) output sequence
        """
        # Get modulation parameters
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=1)
        )

        # Self-attention with modulation
        x_norm = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + gate_msa.unsqueeze(1) * attn_out

        # MLP with modulation
        x_norm = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(x_norm)

        return x


class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    Applies adaptive layer norm and projects to output channels.
    """

    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(
            hidden_size, patch_size * patch_size * out_channels, bias=True
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class DiT(nn.Module):
    """
    Diffusion Transformer (DiT) for latent flow matching.

    Based on "Scalable Diffusion Models with Transformers" (Peebles & Xie, 2023).
    Adapted for flow matching velocity prediction.
    """

    def __init__(
        self,
        input_size: int = 32,
        patch_size: int = 2,
        in_channels: int = 4,
        hidden_size: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        """
        Args:
            input_size: Spatial size of latent input (e.g., 32 for 256px images with 8x VAE)
            patch_size: Size of each patch (typically 2 for latent DiT)
            in_channels: Number of input channels (4 for SD VAE)
            hidden_size: Transformer hidden dimension
            depth: Number of transformer blocks
            num_heads: Number of attention heads
            mlp_ratio: MLP hidden dim multiplier
            dropout: Dropout rate
        """
        super().__init__()
        self.input_size = input_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = in_channels  # Velocity has same shape as input
        self.num_heads = num_heads

        # Patch embedding
        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size)
        self.num_patches = self.x_embedder.num_patches

        # Timestep embedding
        self.t_embedder = TimestepEmbedder(hidden_size)

        # Positional embedding (learnable)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, hidden_size))

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [DiTBlock(hidden_size, num_heads, mlp_ratio, dropout) for _ in range(depth)]
        )

        # Final layer
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

        # Initialize weights
        self.initialize_weights()

    def initialize_weights(self):
        """Initialize weights following DiT paper."""

        # Initialize transformer layers
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize positional embedding
        nn.init.normal_(self.pos_embed, std=0.02)

        # Initialize patch embedding like a linear layer
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize timestep embedding MLP
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers (DiT-specific initialization)
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out final layer
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convert patch embeddings back to spatial tensor.

        Args:
            x: (B, num_patches, patch_size**2 * C) patch embeddings

        Returns:
            (B, C, H, W) spatial tensor
        """
        c = self.out_channels
        p = self.patch_size
        h = w = self.input_size // p

        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        x = x.reshape(x.shape[0], c, h * p, w * p)
        return x

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of DiT.

        Args:
            x: (B, C, H, W) noisy latent tensor
            t: (B,) timesteps in [0, 1000]

        Returns:
            (B, C, H, W) predicted velocity
        """
        # Normalize timesteps to [0, 1] for embedding
        t_normalized = t / 1000.0

        # Embed patches and add positional embedding
        x = self.x_embedder(x) + self.pos_embed

        # Embed timestep
        c = self.t_embedder(t_normalized)

        # Apply transformer blocks
        for block in self.blocks:
            x = block(x, c)

        # Final layer
        x = self.final_layer(x, c)

        # Unpatchify to spatial tensor
        x = self.unpatchify(x)

        return x


class DiTWrapper(nn.Module):
    """Wrapper to make DiT compatible with the flow matching interface."""

    def __init__(self, dit: DiT):
        super().__init__()
        self.dit = dit

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> "ModelOutput":
        output = self.dit(x, timesteps)
        return ModelOutput(sample=output)


class ModelOutput:
    """Simple output class to match diffusers interface."""

    def __init__(self, sample: torch.Tensor):
        self.sample = sample


# =============================================================================
# DiT Model Configurations (similar to DiT paper)
# =============================================================================


# DiT model configurations: (hidden_size, depth, num_heads)
DIT_CONFIGS = {
    "S": (384, 12, 6),  # ~33M params
    "B": (768, 12, 12),  # ~130M params
    "L": (1024, 24, 16),  # ~458M params
    "XL": (1152, 28, 16),  # ~675M params
}


def get_dit(
    name: str,
    latent_size: int = 32,
    latent_channels: int = 4,
) -> DiTWrapper:
    """
    Create a DiT model from a simple string identifier.

    Args:
        name: Model name in format "DiT-{size}/{patch}" e.g., "DiT-S/2", "DiT-B/4"
        latent_size: Spatial size of latent input
        latent_channels: Number of latent channels (4 for SD VAE)

    Returns:
        DiTWrapper model

    Examples:
        >>> model = get_dit("DiT-S/2")  # DiT-Small with patch size 2
        >>> model = get_dit("DiT-B/4")  # DiT-Base with patch size 4
    """
    # Parse the model name (case-insensitive)
    name_upper = name.upper()
    if not name_upper.startswith("DIT-"):
        raise ValueError(f"Model name must start with 'DiT-', got: {name}")

    try:
        size_patch = name_upper[4:]  # Remove "DIT-" prefix
        size, patch_str = size_patch.split("/")
        patch_size = int(patch_str)
    except ValueError as exc:
        raise ValueError(
            f"Invalid model name format: {name}. Expected format: 'DiT-{{size}}/{{patch}}' "
            f"e.g., 'DiT-S/2', 'DiT-B/4'. Valid sizes: {list(DIT_CONFIGS.keys())}"
        ) from exc

    if size not in DIT_CONFIGS:
        raise ValueError(
            f"Unknown DiT size: {size}. Valid sizes: {list(DIT_CONFIGS.keys())}"
        )

    hidden_size, depth, num_heads = DIT_CONFIGS[size]

    dit = DiT(
        input_size=latent_size,
        patch_size=patch_size,
        in_channels=latent_channels,
        hidden_size=hidden_size,
        depth=depth,
        num_heads=num_heads,
    )
    return DiTWrapper(dit)


def DiT_S(
    latent_size: int = 32, latent_channels: int = 4, patch_size: int = 2
) -> DiTWrapper:
    """DiT-S/2 configuration (~33M params)"""
    return get_dit(f"DiT-S/{patch_size}", latent_size, latent_channels)


def DiT_B(
    latent_size: int = 32, latent_channels: int = 4, patch_size: int = 2
) -> DiTWrapper:
    """DiT-B/2 configuration (~130M params)"""
    return get_dit(f"DiT-B/{patch_size}", latent_size, latent_channels)


def DiT_L(
    latent_size: int = 32, latent_channels: int = 4, patch_size: int = 2
) -> DiTWrapper:
    """DiT-L/2 configuration (~458M params)"""
    return get_dit(f"DiT-L/{patch_size}", latent_size, latent_channels)


def DiT_XL(
    latent_size: int = 32, latent_channels: int = 4, patch_size: int = 2
) -> DiTWrapper:
    """DiT-XL/2 configuration (~675M params)"""
    return get_dit(f"DiT-XL/{patch_size}", latent_size, latent_channels)


# =============================================================================
# MLP-Mixer Architecture
# =============================================================================


class MixerBlock(nn.Module):
    """MLP-Mixer style block: token and channel mixing."""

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

        # Use Tanh for digital twin (hardware-compatible), GELU otherwise
        act = nn.Tanh() if digital_twin else nn.GELU()

        self.token_mlp = nn.Sequential(
            nn.Linear(num_patches, token_hidden),
            act,
            nn.Linear(token_hidden, num_patches),
        )

        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, channel_hidden),
            act,
            nn.Linear(channel_hidden, dim),
        )

        # Skip LayerNorm for digital twin (hardware constraints)
        self.ln1 = nn.Identity() if digital_twin else nn.LayerNorm(dim)
        self.ln2 = nn.Identity() if digital_twin else nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N, dim)
        t_emb: (B, dim)
        """
        if t_emb is not None:
            x = x + t_emb.unsqueeze(1)

        # Token mixing
        y = self.ln1(x)
        y = y.transpose(1, 2)
        y = self.token_mlp(y)
        y = y.transpose(1, 2)
        x = x + y

        # Channel mixing
        y = self.ln2(x)
        y = self.channel_mlp(y)
        x = x + y

        return x


class MLPMixer(nn.Module):
    """
    MLP-Mixer for latent flow matching.

    - Patchify latents with configurable patch size
    - MLP-Mixer backbone over patch tokens
    - Sinusoidal time embedding + MLP conditioning
    - Predicts velocity with same shape as input

    Args:
        digital_twin: If True, uses Tanh activations and no LayerNorm
                      for hardware-compatible analog implementation.
    """

    def __init__(
        self,
        input_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 4,
        dim: int = 512,
        depth: int = 16,
        expansion_factor: float = 2.0,
        digital_twin: bool = True,
    ):
        super().__init__()

        self.input_size = input_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.digital_twin = digital_twin

        assert (
            input_size % patch_size == 0
        ), "input_size must be divisible by patch_size"

        # Reuse DiT's PatchEmbed (Conv2d-based patchification)
        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, dim)
        self.num_patches = self.x_embedder.num_patches

        # Reuse DiT's learnable positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, dim))

        # Reuse DiT's TimestepEmbedder (sinusoidal + MLP)
        self.t_embedder = TimestepEmbedder(dim)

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

        self.out_proj = nn.Linear(dim, in_channels * patch_size * patch_size)

        # Initialize weights
        self.initialize_weights()

    def initialize_weights(self):
        """Initialize weights following DiT conventions."""

        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize positional embedding
        nn.init.normal_(self.pos_embed, std=0.02)

        # Initialize patch embedding like a linear layer
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize timestep embedding MLP
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out output projection
        nn.init.constant_(self.out_proj.weight, 0)
        nn.init.constant_(self.out_proj.bias, 0)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convert patch embeddings back to spatial tensor.

        Args:
            x: (B, num_patches, patch_size**2 * C) patch embeddings

        Returns:
            (B, C, H, W) spatial tensor
        """
        c = self.out_channels
        p = self.patch_size
        h = w = self.input_size // p

        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        x = x.reshape(x.shape[0], c, h * p, w * p)
        return x

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W) noisy latent
        t: (B,) timesteps in [0, 1000]
        returns: (B, C, H, W) predicted velocity
        """
        # Normalize timesteps to [0, 1] for embedding
        t_normalized = t / 1000.0

        # Embed patches and add positional embedding (reuses DiT's PatchEmbed)
        x = self.x_embedder(x) + self.pos_embed

        # Embed timestep (reuses DiT's TimestepEmbedder)
        t_emb = self.t_embedder(t_normalized)

        # Mixer blocks
        for block in self.blocks:
            x = block(x, t_emb)

        # Project back to patches and unpatchify (reuses DiT's unpatchify logic)
        x = self.out_proj(x)
        x = self.unpatchify(x)

        return x


class MixerWrapper(nn.Module):
    """Wrapper to make MLPMixer compatible with the flow matching interface."""

    def __init__(self, mixer: MLPMixer):
        super().__init__()
        self.mixer = mixer

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> "ModelOutput":
        output = self.mixer(x, timesteps)
        return ModelOutput(sample=output)


# Mixer model configurations: (dim, depth)
MIXER_CONFIGS = {
    "S": (384, 12),  # ~15M params
    "B": (512, 16),  # ~35M params
    "L": (768, 24),  # ~100M params
}


def get_mixer(
    name: str,
    latent_size: int = 32,
    latent_channels: int = 4,
    digital_twin: bool = False,
) -> MixerWrapper:
    """
    Create an MLPMixer model from a simple string identifier.

    Args:
        name: Model name in format "Mixer-{size}/{patch}" e.g., "Mixer-S/4", "Mixer-B/2"
        latent_size: Spatial size of latent input
        latent_channels: Number of latent channels (4 for SD VAE)
        digital_twin: If True, uses Tanh activations and no LayerNorm for hardware compatibility

    Returns:
        MixerWrapper model

    Examples:
        >>> model = get_mixer("Mixer-S/4")  # Mixer-Small with patch size 4
        >>> model = get_mixer("Mixer-B/2", digital_twin=True)  # Hardware-compatible version
    """
    name_upper = name.upper()
    if not name_upper.startswith("MIXER-"):
        raise ValueError(f"Model name must start with 'Mixer-', got: {name}")

    try:
        size_patch = name_upper[6:]  # Remove "MIXER-" prefix
        size, patch_str = size_patch.split("/")
        patch_size = int(patch_str)
    except ValueError as exc:
        raise ValueError(
            f"Invalid model name format: {name}. Expected format: 'Mixer-{{size}}/{{patch}}' "
            f"e.g., 'Mixer-S/4', 'Mixer-B/2'. Valid sizes: {list(MIXER_CONFIGS.keys())}"
        ) from exc

    if size not in MIXER_CONFIGS:
        raise ValueError(
            f"Unknown Mixer size: {size}. Valid sizes: {list(MIXER_CONFIGS.keys())}"
        )

    dim, depth = MIXER_CONFIGS[size]

    mixer = MLPMixer(
        input_size=latent_size,
        patch_size=patch_size,
        in_channels=latent_channels,
        dim=dim,
        depth=depth,
        digital_twin=digital_twin,
    )
    return MixerWrapper(mixer)


# =============================================================================
# Create pre-defined models and load from checkpoints
# =============================================================================


def create_model(
    architecture: str,
    model_size: str,
    latent_size: int,
    latent_channels: int,
    patch_size: int = 2,
) -> nn.Module:
    """
    Create a model based on architecture and size specifications.

    Args:
        architecture: "unet", "dit", or "mixer"
        model_size: For DiT/Mixer: "S", "B", "L", "XL". For UNet: ignored
        latent_size: Spatial size of latents
        latent_channels: Number of latent channels
        patch_size: Patch size for DiT/Mixer

    Returns:
        Instantiated model
    """
    if architecture == "unet":
        model = UNet2DModel(
            sample_size=latent_size,
            in_channels=latent_channels,
            out_channels=latent_channels,
            layers_per_block=2,
            block_out_channels=(128, 256, 512, 512),
            down_block_types=(
                "DownBlock2D",
                "DownBlock2D",
                "AttnDownBlock2D",
                "AttnDownBlock2D",
            ),
            up_block_types=(
                "AttnUpBlock2D",
                "AttnUpBlock2D",
                "UpBlock2D",
                "UpBlock2D",
            ),
        )
    elif architecture == "dit":
        model_configs = {
            "S": DiT_S,
            "B": DiT_B,
            "L": DiT_L,
            "XL": DiT_XL,
        }
        if model_size not in model_configs:
            raise ValueError(
                f"Unknown DiT model size: {model_size}. Choose from {list(model_configs.keys())}"
            )
        model = model_configs[model_size](
            latent_size=latent_size,
            latent_channels=latent_channels,
            patch_size=patch_size,
        )
    elif architecture == "mixer":
        if model_size not in MIXER_CONFIGS:
            raise ValueError(
                f"Unknown Mixer model size: {model_size}. Choose from {list(MIXER_CONFIGS.keys())}"
            )
        model = get_mixer(
            name=f"Mixer-{model_size}/{patch_size}",
            latent_size=latent_size,
            latent_channels=latent_channels,
        )
    else:
        raise ValueError(
            f"Unknown architecture: {architecture}. Choose 'unet', 'dit', or 'mixer'"
        )

    return model


def load_model_from_checkpoint(
    checkpoint_path: str,
    architecture: str = "unet",
    vae_model_id: str = "stabilityai/sd-vae-ft-mse",
    latent_size: int = 32,
    latent_channels: int = 4,
    device: torch.device = torch.device("cuda"),
    use_ema: bool = True,
) -> "tuple[nn.Module, AutoencoderKL]":
    """
    Load a trained flow matching model from a checkpoint.

    Args:
        checkpoint_path: Path to the checkpoint file (.pt)
        architecture: Model architecture ("unet", DiT format like "dit-s/2", or Mixer format like "mixer-s/4")
        vae_model_id: HuggingFace model ID for the VAE
        latent_size: Spatial size of latents (IMAGE_SIZE // 8)
        latent_channels: Number of latent channels (4 for SD VAE)
        device: Device to load the model on
        use_ema: Whether to load EMA weights (if available in checkpoint)

    Returns:
        Tuple of (model, vae)
    """
    print(f"Loading checkpoint from {checkpoint_path}...")

    # Create model architecture
    if architecture.upper().startswith("DIT"):
        model = get_dit(
            name=architecture,
            latent_size=latent_size,
            latent_channels=latent_channels,
        )
    elif architecture.upper().startswith("MIXER"):
        model = get_mixer(
            name=architecture,
            latent_size=latent_size,
            latent_channels=latent_channels,
        )
    else:
        model = create_model(
            architecture=architecture,
            model_size="B",  # Not used for unet
            latent_size=latent_size,
            latent_channels=latent_channels,
        )

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    # Handle both full checkpoint and state_dict-only saves
    if "model" in checkpoint:
        # Check if EMA weights are available and requested
        if use_ema and "ema" in checkpoint:
            print("  Loading EMA weights...")
            ema = EMA(model)
            ema.load_state_dict(checkpoint["ema"])
            ema.apply_shadow(model)
            print(f"  EMA decay: {checkpoint['ema']['decay']}")
        else:
            model.load_state_dict(checkpoint["model"])
            if use_ema:
                print("  EMA weights not found in checkpoint, using regular weights")
        print(f"  Loaded from step {checkpoint.get('global_step', 'unknown')}")
        print(f"  Epoch: {checkpoint.get('epoch', 'unknown')}")
    else:
        # Assume it's just the state dict (e.g., final_model.pt or final_model_ema.pt)
        model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()

    # Load VAE
    print(f"Loading VAE from {vae_model_id}...")
    vae = AutoencoderKL.from_pretrained(
        vae_model_id,
        torch_dtype=torch.float32,
    )
    vae = vae.to(device)
    vae.eval()
    vae.requires_grad_(False)

    print("Model loaded successfully!")
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    return model, vae
