import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as D
from dataclasses import dataclass
from tqdm import tqdm
import wandb
import matplotlib.pyplot as plt
import os
import torchvision
import numpy as np
import math
from typing import List, Callable, Union, Any, TypeVar, Tuple
import shutil
import omegaconf

Tensor = TypeVar("torch.tensor")


from torch import nn
from abc import ABC, abstractmethod
from omegaconf import OmegaConf

from diffusers.models.modeling_utils import ModelMixin
from diffusers.configuration_utils import ConfigMixin, register_to_config


# nice repo: https://github.com/AntixK/PyTorch-VAE/blob/master/models/vanilla_vae.py


def get_vae_model(model_name, config, data_shape, **kwargs):
    if model_name == "VAE_fc":
        vae = VAE_fc(input_dim=math.prod(data_shape), **config.model)
    elif model_name == "VAE_conv":
        vae = VAE_conv(input_shape=data_shape, **config.model)
    elif model_name == "Autoencoder":
        vae = Autoencoder(input_shape=data_shape, **config.model)
    return vae


def save_config_yaml(config):
    OmegaConf.save(
        config=config,
        f=os.path.join(wandb.run.dir, "vae.yaml"),
    )
    print("VAE config saved.")


def load_vae_from_wandb(
    vae_run_id,
    data_shape,
    WANDB_TEAM_NAME="inverse_problems",
    WANDB_PROJECT_NAME="aocflow_fabian_debug",  # "aocflow_fabian_debug"
):
    if vae_run_id == "":
        raise ValueError(
            "VAE must be trained before training diffusion model. Alternatively, load a pretrained VAE from a previous run."
        )

    print(f"Loading pretrained VAE from run {vae_run_id}...")
    run_path = f"{WANDB_TEAM_NAME}/{WANDB_PROJECT_NAME}/{vae_run_id}"
    model_path = "diffusion_pytorch_model.bin"
    vae_conf_path = "vae.yaml"
    config_path = "config.json"
    try:
        # Backward compatibility
        wandb.restore(model_path, run_path=run_path)
        wandb.restore(config_path, run_path=run_path)
        wandb.restore(vae_conf_path, run_path=run_path)
    except Exception as e:
        model_path = os.path.join("files", model_path)
        vae_conf_path = os.path.join("files", vae_conf_path)
        config_path = os.path.join("files", config_path)
        wandb.restore(model_path, run_path=run_path)
        wandb.restore(config_path, run_path=run_path)
        wandb.restore(vae_conf_path, run_path=run_path)

    # load directly from the file for now
    vae_config = omegaconf.OmegaConf.load(os.path.join(wandb.run.dir, vae_conf_path))

    # get_vae_model(model_name, config, data_shape, **kwargs):
    vae = get_vae_model(
        model_name=vae_config.model.name, config=vae_config, data_shape=data_shape
    )

    # loading the state dict manually rather than using from_pretrained
    state_dict = torch.load(os.path.join(wandb.run.dir, model_path))
    vae.load_state_dict(state_dict)
    vae = vae.to("cuda")
    # vae = vae.from_pretrained(os.path.join(wandb.run.dir)).to("cuda")

    # freeze the weights of the VAE
    for param in vae.parameters():
        param.requires_grad = False
    print("Pretrained VAE loaded.")
    return vae


# a simple MLP network with 3 layers
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class Autoencoder(ModelMixin, ConfigMixin):
    def __init__(self, input_shape, z_dim, **kwargs):
        super().__init__()

        self.encoder = nn.Linear(in_features=math.prod(input_shape), out_features=z_dim)
        self.decoder = nn.Linear(in_features=z_dim, out_features=math.prod(input_shape))

        # self.encoder = MLP(
        #     input_dim=math.prod(input_shape),
        #     hidden_dim=512,
        #     output_dim=z_dim,
        # )
        # self.decoder = MLP(
        #     input_dim=z_dim,
        #     hidden_dim=512,
        #     output_dim=math.prod(input_shape),
        # )

        self.z_dim = z_dim

    def encode(self, x):
        """
        Encodes the input x into a latent representation.
        """
        return self.encoder(x)

    def decode(self, z):
        """
        Decodes the latent representation z back into the original input space.
        """
        return self.decoder(z)

    def forward(self, x, compute_loss: bool = True, **kwargs):
        """
        Forward pass through the autoencoder.
        Args:
            x (torch.Tensor): Input tensor.
            compute_loss (bool): Whether to compute the loss.
        Returns:
            VAEOutput: A dataclass containing the encoded latent representation,
                       decoded output, and loss components.
        """
        z = self.encode(x)
        x_hat = self.decode(z)

        # MSE between x and x_hat
        loss = F.mse_loss(x_hat, x, reduction="mean")

        class Q_z_x_dummy:
            def __init__(self, loc):
                self.loc = loc

        # some variables are dummies
        return VAEOutput(
            q_z_x=Q_z_x_dummy(loc=z),
            z_sample=z,
            mean_p_x_z=x_hat,
            loss=loss,
            loss_recon=torch.tensor([0.0]),
            loss_kl=torch.tensor([0.0]),
        )


class GaussianVAE(ABC, ModelMixin, ConfigMixin):
    def __init__(self):
        super().__init__()

    def encode(self, x, eps: float = 1e-8):
        x = self.encoder(x)
        mu, logvar = torch.chunk(x, 2, dim=-1)
        scale = self.softplus(logvar) + eps
        scale_tril = torch.diag_embed(scale)
        return torch.distributions.MultivariateNormal(mu, scale_tril=scale_tril)

    def reparameterize(self, dist):
        return dist.rsample()

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x, beta, compute_loss: bool = True):
        q_z_x = self.encode(x)
        z = self.reparameterize(q_z_x)
        mean_p_x_z = self.decode(z)

        if not compute_loss:
            return VAEOutput(
                z_dist=q_z_x,
                z_sample=z,
                mean_p_x_z=mean_p_x_z,
                loss=None,
                loss_recon=None,
                loss_kl=None,
            )

        # loss_recon = F.mse_loss(recon_x, x, reduction='none').sum(-1).mean()
        loss_recon = (
            D.Independent(D.Normal(loc=mean_p_x_z, scale=1), 1).log_prob(x).mean()
        )
        std_normal = D.MultivariateNormal(
            torch.zeros_like(z, device=z.device),
            scale_tril=torch.eye(z.shape[-1], device=z.device)
            .unsqueeze(0)
            .expand(z.shape[0], -1, -1),
        )
        loss_kl = torch.distributions.kl.kl_divergence(q_z_x, std_normal).mean()

        loss = -(loss_recon - beta * loss_kl)

        return VAEOutput(
            q_z_x=q_z_x,
            z_sample=z,
            mean_p_x_z=mean_p_x_z,
            loss=loss,
            loss_recon=loss_recon,
            loss_kl=loss_kl,
        )


@dataclass
class VAEOutput:
    """
    Dataclass for VAE output.

    Attributes:
        q_z_x (torch.distributions.Distribution): The distribution of the latent variable z given x.
        z_sample (torch.Tensor): The sampled value of the latent variable z.
        x_recon (torch.Tensor): The reconstructed output from the VAE.
        loss (torch.Tensor): The overall loss of the VAE.
        loss_recon (torch.Tensor): The reconstruction loss component of the VAE loss.
        loss_kl (torch.Tensor): The KL divergence component of the VAE loss.
    """

    q_z_x: torch.distributions.Distribution
    z_sample: torch.Tensor
    mean_p_x_z: torch.Tensor

    loss: torch.Tensor
    loss_recon: torch.Tensor
    loss_kl: torch.Tensor


class VAE_fc(GaussianVAE):
    @register_to_config
    def __init__(self, input_dim, hidden_dim, z_dim, **kwargs):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.z_dim = z_dim

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * z_dim),  # 2 for mean and variance
            # nn.Linear(input_dim, 2 * z_dim)   # 2 for mean and variance
        )
        self.softplus = nn.Softplus()

        self.decoder = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, input_dim),
            # nn.Linear(z_dim, input_dim)
        )


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels, eps=1e-5, affine=True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        # Normalize across channels (dim=1), per pixel
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False)
        x = (x - mean) / (std + self.eps)
        if self.affine:
            x = x * self.weight + self.bias
        return x


class InstanceNormLike(nn.Module):
    def __init__(self, num_channels, eps=1e-5, affine=True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        # Normalize per channel per sample
        N, C, H, W = x.size()
        mean = x.view(N, C, -1).mean(dim=2, keepdim=True).view(N, C, 1, 1)
        std = x.view(N, C, -1).std(dim=2, keepdim=True).view(N, C, 1, 1)
        x = (x - mean) / (std + self.eps)
        if self.affine:
            x = x * self.weight + self.bias
        return x


class ResidualBlock(nn.Module):
    """A flexible ResNet-style block with configurable convolutional layers."""

    def __init__(
        self,
        in_channels,
        out_channels,
        res,
        num_layers=2,
        resnet=True,
        kernel_size=3,
        stride=1,
        padding=1,
    ):
        super().__init__()
        self.resnet = resnet
        layers = []

        for i in range(num_layers):
            layers.append(
                nn.Conv2d(
                    in_channels if i == 0 else out_channels,
                    out_channels,
                    kernel_size,
                    stride if i == 0 else 1,  # Apply stride only on first layer
                    padding,
                    bias=False,
                )
            )
            layers.append(nn.BatchNorm2d(out_channels))
            # layers.append(nn.LayerNorm([out_channels, res, res]))
            # layers.append(LayerNorm2d(out_channels))

            # ---
            # print("out_channels: ", out_channels)
            # if out_channels == 3:
            #     num_groups = 3
            # elif out_channels == 1:
            #     num_groups = 1
            # num_groups = (
            #     32 if 32 <= out_channels else out_channels
            # )  # <=> min(32, num_groups)
            # # num_groups = int(out_channels / 2)
            # # print("num_groups: ", num_groups)
            # layers.append(
            #     nn.GroupNorm(
            #         num_groups=num_groups,
            #         num_channels=out_channels,
            #     )
            # )  # also worked, but no running statistics
            # ---

            # layers.append(InstanceNormLike(out_channels))  # didn't try it yet
            # no activation on the last layer
            if i < num_layers - 1:
                layers.append(nn.SiLU())

        self.conv_layers = nn.Sequential(*layers)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, 1, stride, bias=False)
            if resnet and in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x):
        out = self.conv_layers(x)
        return out + self.skip(x) if self.resnet else out


class VAE_conv(GaussianVAE):
    """
    A VAE with convolutional layers, optionally as a ResNet.

    Google docstring:

    input_shape: the shape of an input image (C, H, W)
    out_channels: a list of the number of output channels in each conv layer. Do use this list!!!
    z_dim: the dimensionality of the latent space
    num_conv_layers: number of convolutional layers per residual block
    resnet: whether to use skip connections in the residual blocks
    """

    def __init__(
        self,
        input_shape,
        out_channels,
        z_dim,
        num_conv_layers_per_block=2,
        resnet=True,
        n_blocks_per_res=2,
        **kwargs
    ):
        super().__init__()

        self.input_shape = input_shape
        self.z_dim = z_dim
        self.resnet = resnet

        C, H, W = input_shape
        channels = [C] + out_channels  # Include input channels in the list
        res_list = [
            H // 2**i for i in range(len(out_channels))
        ]  # resolution of each level

        conv_out_dim = (
            (H // 2 ** len(out_channels))
            * (W // 2 ** len(out_channels))
            * out_channels[-1]
        )
        self.fc_q_z_x = nn.Linear(conv_out_dim, z_dim * 2)
        self.softplus = nn.Softplus()

        # Encoder with pooling for downsampling
        encoder_list = []
        for i in range(len(out_channels)):
            for j in range(n_blocks_per_res):
                encoder_list.append(
                    ResidualBlock(
                        channels[i],
                        (channels[i + 1] if j == n_blocks_per_res - 1 else channels[i]),
                        res=res_list[i],
                        num_layers=num_conv_layers_per_block,
                        resnet=resnet,
                    )
                )
            encoder_list.append(
                nn.AvgPool2d(kernel_size=2),  # Pooling to reduce resolution)
            )

        # flatten, starting from the second dim
        encoder_list += [nn.Flatten(start_dim=1), self.fc_q_z_x]
        self.encoder = nn.Sequential(*encoder_list)

        # Decoder mirroring the encoder
        decoder_list = []
        self.fc_z = nn.Linear(z_dim, conv_out_dim)
        decoder_list.append(self.fc_z)
        decoder_list.append(
            nn.Unflatten(
                1,
                (
                    out_channels[-1],
                    H // 2 ** len(out_channels),
                    W // 2 ** len(out_channels),
                ),
            ),  # Reshape to 4D
        )

        # bottleneck NN
        # for j in range(n_blocks_per_res):
        #     decoder_list.append(
        #         ResidualBlock(
        #             rev_channels[0],
        #             (rev_channels[0]),
        #             res=H // 2 ** len(out_channels),
        #             num_layers=num_conv_layers,
        #             resnet=resnet,
        #         )
        #     )

        rev_channels = list(reversed(out_channels)) + [C]
        for i in range(len(out_channels)):
            decoder_list.append(
                nn.Upsample(scale_factor=2, mode="nearest")
            )  # Upsampling
            for j in range(n_blocks_per_res):
                decoder_list.append(
                    ResidualBlock(
                        rev_channels[i],
                        (
                            rev_channels[i + 1]
                            if j == n_blocks_per_res - 1
                            else rev_channels[i]
                        ),
                        res=res_list[len(res_list) - i - 1],
                        num_layers=num_conv_layers_per_block,
                        resnet=resnet,
                    )
                )
        self.decoder = nn.Sequential(*decoder_list)


# class BaseVAE(nn.Module):
#     """
#     Copied from: https://github.com/AntixK/PyTorch-VAE/blob/master/models/base.py
#     """

#     def __init__(self) -> None:
#         super(BaseVAE, self).__init__()

#     def encode(self, input: Tensor) -> List[Tensor]:
#         raise NotImplementedError

#     def decode(self, input: Tensor) -> Any:
#         raise NotImplementedError

#     def sample(self, batch_size:int, current_device: int, **kwargs) -> Tensor:
#         raise NotImplementedError

#     def generate(self, x: Tensor, **kwargs) -> Tensor:
#         raise NotImplementedError

#     @abstractmethod
#     def forward(self, *inputs: Tensor) -> Tensor:
#         pass

#     @abstractmethod
#     def loss_function(self, *inputs: Any, **kwargs) -> Tensor:
#         pass

# class VAE_conv(BaseVAE):
#     """
#     Copied from: https://github.com/AntixK/PyTorch-VAE/blob/master/models/vanilla_vae.py
#     """
#     def __init__(self,
#                  in_channels: int,
#                  input_shape: Tuple[int, int, int],
#                  latent_dim: int,
#                  hidden_dims: List = None,
#                  **kwargs) -> None:
#         super(VAE_conv, self).__init__()

#         self.input_shape = input_shape
#         self.latent_dim = latent_dim

#         modules = []
#         if hidden_dims is None:
#             hidden_dims = [32, 64, 128, 256, 512]

#         # Build Encoder
#         for h_dim in hidden_dims:
#             modules.append(
#                 nn.Sequential(
#                     nn.Conv2d(in_channels, out_channels=h_dim,
#                               kernel_size= 3, stride= 2, padding  = 1),
#                     nn.BatchNorm2d(h_dim),
#                     nn.LeakyReLU())
#             )
#             in_channels = h_dim

#         self.encoder = nn.Sequential(*modules)
#         self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
#         self.fc_var = nn.Linear(hidden_dims[-1], latent_dim)


#         # Build Decoder
#         modules = []

#         hidden_dims.reverse()

#         self.decoder_input = nn.Linear(latent_dim, hidden_dims[0])

#         for i in range(len(hidden_dims) - 1):
#             out_channels = hidden_dims[i + 1] if i != len(hidden_dims) - 2 else in_channels
#             modules.append(
#                 nn.Sequential(
#                     nn.ConvTranspose2d(hidden_dims[i],
#                                        out_channels,
#                                        kernel_size=3,
#                                        stride = 2,
#                                        padding=1,
#                                        output_padding=1),
#                     nn.BatchNorm2d(hidden_dims[i + 1]),
#                     nn.LeakyReLU())
#             )


#         self.decoder = nn.Sequential(*modules)

#         # self.final_layer = nn.Sequential(
#         #                     nn.ConvTranspose2d(hidden_dims[-1],
#         #                                        hidden_dims[-1],
#         #                                        kernel_size=3,
#         #                                        stride=2,
#         #                                        padding=1,
#         #                                        output_padding=1),
#         #                     nn.BatchNorm2d(hidden_dims[-1]),
#         #                     nn.LeakyReLU(),
#         #                     nn.Conv2d(hidden_dims[-1], out_channels= 1,
#         #                               kernel_size= 3, padding= 1),
#         #                     nn.Tanh())

#         # # must be after the model is instantiated with some parameters
#         # self.device = next(self.parameters()).device
#         # print("here")

#     def encode(self, input: Tensor) -> List[Tensor]:
#         """
#         Encodes the input by passing through the encoder network
#         and returns the latent codes.
#         :param input: (Tensor) Input tensor to encoder [N x C x H x W]
#         :return: (Tensor) List of latent codes
#         """
#         result = self.encoder(input)
#         result = torch.flatten(result, start_dim=1)

#         # Split the result into mu and var components
#         # of the latent Gaussian distribution
#         mu = self.fc_mu(result)
#         log_var = self.fc_var(result)

#         return [mu, log_var]

#     def decode(self, z: Tensor) -> Tensor:
#         """
#         Maps the given latent codes
#         onto the image space.
#         :param z: (Tensor) [B x D]
#         :return: (Tensor) [B x C x H x W]
#         """
#         result = self.decoder_input(z)
#         result = result.view(-1, self.latent_dim, 2, 2)  # TODO make general
#         result = self.decoder(result)
#         # result = self.final_layer(result)
#         return result

#     def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
#         """
#         Reparameterization trick to sample from N(mu, var) from
#         N(0,1).
#         :param mu: (Tensor) Mean of the latent Gaussian [B x D]
#         :param logvar: (Tensor) Standard deviation of the latent Gaussian [B x D]
#         :return: (Tensor) [B x D]
#         """
#         std = torch.exp(0.5 * logvar)
#         eps = torch.randn_like(std)
#         return eps * std + mu

#     def forward(self, input: Tensor, beta, **kwargs) -> List[Tensor]:
#         mu, log_var = self.encode(input)
#         z_sample = self.reparameterize(mu, log_var)
#         z = self.decode(z_sample)

#         recon = z

#         loss, loss_recon, loss_kl = self.loss_function(recons=recon, input=input, mu=mu, log_var=log_var,
#             beta = beta)

#         return VAEOutput(
#             # q_z_x=q_z_x,
#             z_sample=z_sample,
#             mean_p_x_z=recon,
#             loss=loss,
#             loss_recon=loss_recon,
#             loss_kl=loss_kl,
#         )
#         # return  [z, input, mu, log_var]

#     def loss_function(self,
#                       recons,
#                       input,
#                       mu,
#                       log_var,
#                       beta,
#                       **kwargs) -> dict:
#         """
#         Computes the VAE loss function.
#         KL(N(\mu, \sigma), N(0, 1)) = \log \frac{1}{\sigma} + \frac{\sigma^2 + \mu^2}{2} - \frac{1}{2}
#         :param args:
#         :param kwargs:
#         :return:
#         """
#         loss_recon =F.mse_loss(recons, input)
#         loss_kl = torch.mean(-0.5 * torch.sum(1 + log_var - mu ** 2 - log_var.exp(), dim = 1), dim = 0)
#         loss = loss_recon + beta * loss_kl
#         return loss, loss_recon.detach(), loss_kl.detach()

#     def sample(self,
#                num_samples:int,
#                current_device: int, **kwargs) -> Tensor:
#         """
#         Samples from the latent space and return the corresponding
#         image space map.
#         :param num_samples: (Int) Number of samples
#         :param current_device: (Int) Device to run the model
#         :return: (Tensor)
#         """
#         z = torch.randn(num_samples,
#                         self.latent_dim)

#         z = z.to(current_device)

#         samples = self.decode(z)
#         return samples

#     def generate(self, x: Tensor, **kwargs) -> Tensor:
#         """
#         Given an input image x, returns the reconstructed image
#         :param x: (Tensor) [B x C x H x W]
#         :return: (Tensor) [B x C x H x W]
#         """

#         return self.forward(x)[0]
