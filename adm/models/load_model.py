"""
Loads all kinds of models.
AOC specific models are imported only on demand to cut dependencies.
"""

from adm.models.dit import DiT_models, DiT


def get_model(
    name: str,
    from_pretrained=None,
    **kwargs,
):
    ### Load VAE if applicable
    if "vae_path" in kwargs and kwargs["vae_path"] is not None:
        from diffusers.models import AutoencoderKL

        try:
            vae = AutoencoderKL.from_pretrained(kwargs["vae_path"]).eval().to("cuda")
        except OSError:
            vae = (
                AutoencoderKL.from_pretrained(kwargs["vae_path"], subfolder="vae")
                .eval()
                .to("cuda")
            )
        for p in vae.parameters():
            p.requires_grad_(False)
        kwargs["input_shape"] = kwargs["latent_shape"]
        del kwargs["vae_path"]
        del kwargs["latent_shape"]
        del kwargs["latent_scaling"]
    else:
        vae = None
    #########

    if name == "Sequential":
        from adm.models.sequential import Sequential

        model_class = Sequential

    elif name == "DigitalTwin":
        from adm.models.sequential import DigitalTwin

        model_class = DigitalTwin

    elif name == "DigitalTwinResidual":
        from adm.models.sequential import DigitalTwinResidual

        model_class = DigitalTwinResidual

    elif name == "ResnetMLP":
        from adm.models.resnet_mlp import ResnetMLP

        model_class = ResnetMLP

    elif name == "MLPMixer":
        from adm.models.mlp_mixer import MLPMixer

        model_class = MLPMixer

    elif name == "MLPMixerNew":
        from adm.models.mlp_mixer import MLPMixerNew

        model_class = MLPMixerNew

    elif name == "UNet2DModel":
        from diffusers import UNet2DModel

        model_class = UNet2DModel
        kwargs["in_channels"] = kwargs["input_shape"][0]
        kwargs["out_channels"] = kwargs["input_shape"][0]
        kwargs["sample_size"] = kwargs["input_shape"][1:]
        del kwargs["input_shape"]

    elif name in DiT_models.keys():
        model_class = DiT_models[name]
        kwargs["in_channels"] = kwargs["input_shape"][0]
        kwargs["sample_size"] = kwargs["input_shape"][1]
        kwargs["learn_sigma"] = False  # input_channels == output_channels
        del kwargs["input_shape"]
    elif name == "DiT":
        model_class = DiT
        kwargs["in_channels"] = kwargs["input_shape"][0]
        kwargs["sample_size"] = kwargs["input_shape"][1]
        del kwargs["input_shape"]

    elif name == "DigitalTwinWeightTied":
        from adm.models.aoc.digital_twin_model import (
            DigitalTwin,
        )

        model_class = DigitalTwin

    elif name == "FeedForward":
        from adm.models.aoc.mlp import MLP

        model_class = MLP

    elif name == "FeedForwardWeightTied":
        from adm.models.aoc.mlp import MLPWeighttied

        model_class = MLPWeighttied

    elif name == "LatentDigitalTwinWeightTied":
        from adm.models.aoc.digital_twin_model import (
            LatentDigitalTwinWeightTied,
        )
        from adm.utils.latent_utils.vae import load_vae_from_wandb

        # load the VAE config file as it is stored in the VAE run
        vae = load_vae_from_wandb(
            vae_run_id=kwargs["vae_model"]["run_id"],
            WANDB_PROJECT_NAME=kwargs["vae_model"]["project"],
            WANDB_TEAM_NAME=kwargs["vae_model"]["team"],
            data_shape=kwargs["input_shape"],
        )
        kwargs = dict(kwargs)
        kwargs["vae_model"] = vae
        # redefine input_shape for model acting in latent space
        kwargs["input_shape"] = (vae.z_dim,)
        model_class = LatentDigitalTwinWeightTied
    else:
        raise ValueError(f"Model type {name} not recognized.")

    if from_pretrained:
        model = model_class.from_pretrained(from_pretrained, subfolder="unet").to(
            "cuda"
        )
    else:
        model = model_class(**kwargs).to("cuda")

    return model, vae
