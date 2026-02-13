"""
Pipeline for flow matching posterior sampling (FMPS) algorithm.
"""

from typing import Optional, Union, List

import torch
import torch.nn.functional as F

from adm.schedulers.scheduling_flow_matching import FlowMatchingScheduler
from adm.inverse_problems.pipelines.pipeline_inverse_problems import (
    InverseProblemPipeline,
)
from adm.inverse_problems.forward_operators.abstract_forward_operator import (
    ForwardOperator,
)
from adm.inverse_problems.utils.stepsize_schedulers import LikelihoodStepSizeScheduler


class FMPSPipeline(InverseProblemPipeline):
    """
    Pipeline for flow matching posterior sampling (FMPS).
    """

    def __init__(
        self,
        unet: torch.nn.Module,
        scheduler: FlowMatchingScheduler,
        likelihood_step_scheduler: LikelihoodStepSizeScheduler,
        forward_operator: ForwardOperator,
        n_step_predict_original_sample: Optional[int] = None,
    ):
        super().__init__(
            unet=unet,
            scheduler=scheduler,
            likelihood_step_scheduler=likelihood_step_scheduler,
            forward_operator=forward_operator,
        )
        assert isinstance(
            scheduler, FlowMatchingScheduler
        ), "FMPS only supports flow matching schedulers"
        self.n_step_predict_original_sample = n_step_predict_original_sample
        self.gradient_integral = 0
        self.x0 = None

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
        if t == 0:
            # At timestep 0 image is pure noise, need to store this to maximize prior over base distribution
            self.x0 = image

        # 0. Need to differentiate with respect to input for guidance step
        image.requires_grad = True

        #### Diffusion step ####
        # 1. predict noise
        model_output = self.unet(image, t).sample

        # 2. compute contribution of diffusion prior
        scheduler_output = self.scheduler.step(
            model_output, t, image, generator=generator
        )

        # get "previous" sample x_t-1 with unconditional diffusion model
        prev_sample = scheduler_output.prev_sample

        # prediction of x_0 used for likelihood computation
        pred_original_sample = self.predict_original_sample(
            scheduler_output, t, n_steps=self.n_step_predict_original_sample
        )

        # 3. compute likelihood gradient
        loss = (
            torch.norm(self.forward_operator(pred_original_sample) - measurements) ** 2
        )
        likelihood_grad = torch.autograd.grad(loss, image)[0]
        self.gradient_integral += self.scheduler.dt * likelihood_grad

        # 4. compute posterior sample
        posterior_sample = (
            prev_sample
            - self.likelihood_step_scheduler.step_size * self.gradient_integral
            - self.scheduler.dt * self.x0
        )
        # Update lr for likelihood step
        self.likelihood_step_scheduler.step()
        return posterior_sample.detach()
