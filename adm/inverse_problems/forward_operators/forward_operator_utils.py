from typing import Union
import torch

from adm.inverse_problems.forward_operators.abstract_forward_operator import (
    ForwardOperator,
)
from adm.inverse_problems.forward_operators.super_resolution import SuperResolution
from adm.inverse_problems.forward_operators.inpainting import CenteredInpainting
from adm.inverse_problems.forward_operators.colorization import Colorization
from adm.inverse_problems.forward_operators.deblurring import GaussianDeblurring
from adm.inverse_problems.forward_operators.mri import MRIReconstruction


def get_forward_operator(
    name: str, input_shape: Union[tuple, torch.Size], device: str, **kwargs
) -> ForwardOperator:
    """
    Get forward operator by name.
    """
    channels, height, width = input_shape[0], input_shape[1], input_shape[2]
    assert height == width, "Only square images are supported."
    # sets the seed of the generator which is used for the noise generation in the below operators
    rng = torch.Generator(device=device)
    rng.manual_seed(0)  # the noise will be always identical between model runs
    if name == "inpainting_centered":
        return CenteredInpainting(channels, width, device=device, **kwargs)
    elif name == "inpainting_random":
        raise NotImplementedError
    elif name == "superres":
        return SuperResolution(channels, width, device=device, **kwargs)
    elif name == "colorization":
        return Colorization(img_dim=width, device=device, **kwargs)
    elif name == "blur_gaussian":
        return GaussianDeblurring(channels, width, device=device, **kwargs)
    elif name == "mri":
        return MRIReconstruction(channels, width, device=device, **kwargs)
    else:
        raise ValueError(f"Unknown forward operator: {name}")
