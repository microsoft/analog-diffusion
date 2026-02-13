"""
Implement PiGDM as a pipeline.
"""

from typing import Optional, Union, List

import torch
import torch.nn.functional as F

from adm.inverse_problems.pipelines.pipeline_inverse_problems import (
    InverseProblemPipeline,
)
from adm.inverse_problems.forward_operators.abstract_forward_operator import (
    ForwardOperator,
)
from adm.inverse_problems.utils.stepsize_schedulers import LikelihoodStepSizeScheduler
from adm.schedulers.scheduling_flow_matching import FlowMatchingScheduler


class PGDMPipeline(InverseProblemPipeline):
    """
    Pipeline for PiGDM posterior sampling algorithm.
    """

    def __init__(
        self,
        unet: torch.nn.Module,
        scheduler,
        likelihood_step_scheduler: LikelihoodStepSizeScheduler,
        forward_operator: ForwardOperator,
        n_step_predict_original_sample: Optional[int] = None,
    ):
        # assert not isinstance(scheduler, FlowMatchingScheduler), "PiGDM does not support flow matching schedulers"

        super().__init__(
            unet=unet,
            scheduler=scheduler,
            likelihood_step_scheduler=likelihood_step_scheduler,
            forward_operator=forward_operator,
        )
        self.n_step_predict_original_sample = n_step_predict_original_sample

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
        if isinstance(self.scheduler, FlowMatchingScheduler):
            alpha_t = torch.tensor([1.0], device=image.device).reshape(1, 1, 1, 1)
            alpha_s = torch.tensor([1.0], device=image.device).reshape(1, 1, 1, 1)
        else:
            alpha_t = self.scheduler.alphas_cumprod[t]
            s = (t - 1) if t > 0 else -1
            alpha_s = self.scheduler.alphas_cumprod[s]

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
        # grad = (d\hat{x}_0/dx_t)^T @ pinv(H) @ (H(x_t) - y)
        matrix = self.forward_operator.H_pinv(
            self.forward_operator(pred_original_sample) - measurements
        ).reshape(image.size(0), -1)
        loss = (
            matrix.detach()
            * pred_original_sample.view(pred_original_sample.size(0), -1)
        ).sum()
        likelihood_grad = torch.autograd.grad(loss, image)[0]

        # 4. compute posterior sample
        posterior_sample = (
            prev_sample
            - self.likelihood_step_scheduler.step_size
            * alpha_t.sqrt()
            * alpha_s.sqrt()
            * likelihood_grad
        )
        # Update lr for likelihood step
        self.likelihood_step_scheduler.step()
        return posterior_sample.detach()
