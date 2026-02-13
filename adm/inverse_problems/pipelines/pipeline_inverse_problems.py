"""
Implement diffusion posterior sampling (DPS) as a pipeline.
"""

from typing import List, Optional, Tuple, Union
import copy
import numpy as np

import torch
import torch.nn.functional as F

from diffusers.utils.torch_utils import randn_tensor
from diffusers.pipelines import DiffusionPipeline, ImagePipelineOutput
from diffusers import DDPMScheduler, DDIMScheduler

from adm.schedulers.scheduling_flow_matching import FlowMatchingScheduler
from adm.inverse_problems.forward_operators.abstract_forward_operator import (
    ForwardOperator,
)
from adm.inverse_problems.utils.stepsize_schedulers import LikelihoodStepSizeScheduler


class InverseProblemPipeline(DiffusionPipeline):
    """
    Base pipeline for solving inverse problems with diffusion and flow models.
    This is the base class all methods for solving inverse problems with diffusion models should inherit from.
    Simply override the `guidance_step` method to implement a new method.
    """

    def __init__(
        self,
        unet: torch.nn.Module,
        scheduler,
        likelihood_step_scheduler: LikelihoodStepSizeScheduler,
        forward_operator: ForwardOperator,
    ):
        super().__init__()
        assert isinstance(
            scheduler, (DDPMScheduler, DDIMScheduler, FlowMatchingScheduler)
        ), f"InverseProblemPipeline only supports DDPMScheduler, DDIMScheduler and FlowMatchingScheduler, got {type(scheduler)}"
        self.register_modules(
            unet=unet,
            scheduler=scheduler,
            likelihood_step_scheduler=likelihood_step_scheduler,
            forward_operator=forward_operator,
        )

    def __call__(
        self,
        measurements: torch.Tensor,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        num_inference_steps: int = 100,
        output_type: Optional[str] = None,  # "pil",
        return_dict: bool = True,
    ) -> Union[ImagePipelineOutput, Tuple]:
        r"""
        The call function to the pipeline for generation.

        Args:
            batch_size (`int`, *optional*, defaults to 1):
                The number of images to generate.
            generator (`torch.Generator`, *optional*):
                A [`torch.Generator`](https://pytorch.org/docs/stable/generated/torch.Generator.html) to make
                generation deterministic.
            num_inference_steps (`int`, *optional*, defaults to 1000):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference.
            output_type (`str`, *optional*, defaults to `"pil"`):
                The output format of the generated image. Choose between `PIL.Image` or `np.array`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~pipelines.ImagePipelineOutput`] instead of a plain tuple.

        Returns:
            [`~pipelines.ImagePipelineOutput`] or `tuple`:
                If `return_dict` is `True`, [`~pipelines.ImagePipelineOutput`] is returned, otherwise a `tuple` is
                returned where the first element is a list with the generated images
        """

        batch_size = measurements.shape[0]

        # Sample gaussian noise to begin loop
        if isinstance(self.unet.config.sample_size, int):
            image_shape = (
                batch_size,
                self.unet.config.in_channels,
                self.unet.config.sample_size,
                self.unet.config.sample_size,
            )
        else:
            image_shape = (
                batch_size,
                self.unet.config.in_channels,
                *self.unet.config.sample_size,
            )

        assert (
            image_shape[1:] == self.forward_operator.img_shape
        ), "Model and forward operator input shapes do not match"

        image = randn_tensor(
            image_shape,
            generator=generator,
            device=self.unet.device,
            dtype=self.unet.dtype,
        )

        measurements = measurements.to(self.unet.device)

        # set step values
        self.scheduler.set_timesteps(num_inference_steps)

        for t in self.progress_bar(self.scheduler.timesteps):
            image = self.diffusion_and_guidance_step(image, measurements, t, generator)

        image = image.clamp(-1, 1)
        # image = image.cpu()   # .permute(0, 2, 3, 1)   .numpy()
        if output_type == "pil":
            image = self.numpy_to_pil(image.numpy())

        if not return_dict:
            return (image,)

        return ImagePipelineOutput(images=image)

    def predict_original_sample(
        self, scheduler_output, t: int, n_steps: int
    ) -> torch.Tensor:
        """
        Predict the original sample given the noise tensor and the timestep.
        This is only needed for flow matching as diffusion models already predict the original sample.

        Args:
            scheduler_output: The output of the scheduler at the current timestep.
            t (`int`): The current timestep.
            n_steps (`int`): The number of steps to predict the original sample.

        Returns:
            `torch.Tensor`: The predicted original sample.
        """
        if n_steps == 0 or not isinstance(self.scheduler, FlowMatchingScheduler):
            # For diffusion models we only have the 1 step prediction
            return scheduler_output.pred_original_sample

        sample = scheduler_output.prev_sample
        # Make a copy of the scheduler and set the timesteps to predict x_1 from x_t in n_steps
        predictor_scheduler = copy.deepcopy(self.scheduler)
        predictor_scheduler.timesteps = torch.tensor(
            np.linspace(t, 1, n_steps, endpoint=False)
        )

        for t in predictor_scheduler.timesteps:
            model_output = self.unet(sample, t).sample
            sample = predictor_scheduler.step(
                model_output, t, sample, generator=None
            ).prev_sample
        return sample

    def diffusion_and_guidance_step(
        self,
        image: torch.Tensor,
        measurements: torch.Tensor,
        t: int,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]],
    ):
        """
        Combines diffusion step with gradient descent step in likelihood (i.e. classifier guidance step).
        This is where different approaches differ, override this in child classes.
        """
        # 0. Need to differentiate with respect to input for guidance step
        image.requires_grad = True

        #### Diffusion step ####
        # 1. predict noise
        model_output = self.unet(image, t).sample

        # 2. compute contribution of diffusion prior
        scheduler_output = self.scheduler.step(
            model_output, t, image, generator=generator
        )

        # previous image: x_t -> x_t-1 with unconditional diffusion model
        prev_sample = scheduler_output.prev_sample

        ##### Guidance step #####
        # 3. compute likelihood gradient
        loss = F.mse_loss(self.forward_operator(prev_sample), measurements)
        likelihood_grad = torch.autograd.grad(loss, image)[0]

        # 4. compute posterior sample
        posterior_sample = (
            prev_sample - self.likelihood_step_scheduler.step_size * likelihood_grad
        )
        # Update lr for likelihood step
        self.likelihood_step_scheduler.step()
        return posterior_sample.detach()

    def img_to_vec(self, img: torch.Tensor) -> torch.Tensor:
        """
        Flatten image to vector.
        """
        return self.forward_operator.img_to_vec(img)

    def vec_to_img(self, vec: torch.Tensor) -> torch.Tensor:
        """
        Reshape vector to image.
        """
        return self.forward_operator.vec_to_img(vec)

    @staticmethod
    def _is_not_none(*args):
        """
        Checks if arg values are set.
        Huggingface pipelines require defaults for all input parameters, which we set to None.
        """
        assert all(
            arg is not None for arg in args
        ), f"All arguments must be not None, got {args}"
