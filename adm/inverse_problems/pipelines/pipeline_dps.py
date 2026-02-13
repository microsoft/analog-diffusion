"""
Implement diffusion posterior sampling (DPS) as a pipeline.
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
from adm.inverse_problems.utils.stepsize_schedulers import (
    LikelihoodStepSizeScheduler,
)


class DPSPipeline(InverseProblemPipeline):
    """
    Pipeline for diffusion posterior sampling (DPS) algorithm.
    """

    def __init__(
        self,
        unet: torch.nn.Module,
        scheduler,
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
        self._is_not_none(n_step_predict_original_sample)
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
        per_sample_loss = (
            torch.norm(
                self.forward_operator(pred_original_sample) - measurements,
                dim=1,
                p=2,
                keepdim=True,
            )
            ** 2
        )
        loss = per_sample_loss.sum()
        likelihood_grad = torch.autograd.grad(loss, image)[0]

        # 4. compute posterior sample
        posterior_sample = (
            prev_sample
            - self.likelihood_step_scheduler.step_size
            / per_sample_loss.view(
                -1, 1, 1, 1
            )  # broadcast vector (bs, 1) to image shape (bs, 1, 1, 1)
            * likelihood_grad
        )
        # Update lr for likelihood step
        self.likelihood_step_scheduler.step()
        return posterior_sample.detach()
