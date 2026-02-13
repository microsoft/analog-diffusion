"""
Implement RED-diff as a pipeline. Adapted from https://github.com/NVlabs/RED-diff/blob/master/algos/reddiff.py
"""

from typing import Optional, Union, List, Tuple
import torch

from diffusers.pipelines import ImagePipelineOutput

from adm.inverse_problems.pipelines.pipeline_inverse_problems import (
    InverseProblemPipeline,
)
from adm.inverse_problems.forward_operators.abstract_forward_operator import (
    ForwardOperator,
)
from adm.inverse_problems.utils.stepsize_schedulers import LikelihoodStepSizeScheduler
from adm.schedulers.scheduling_flow_matching import FlowMatchingScheduler


class REDDiffPipeline(InverseProblemPipeline):
    """
    Implements RED-diff algorithm by Mardani et al. (2023) (https://arxiv.org/pdf/2305.04391)
    """

    def __init__(
        self,
        unet: torch.nn.Module,
        scheduler,
        likelihood_step_scheduler: LikelihoodStepSizeScheduler,
        forward_operator: ForwardOperator,
        sigma_y: Optional[float] = None,
        lr: float = 0.01,
        sigma_x0: float = 0.0001,
        cond_awd: bool = False,
        denoise_term_weight: bool = "linear",  # "linear", "sqrt", "square", "log", "trunc_linear", "power2over3", "const"
        grad_term_weight: float = 0.5,
        obs_weight: float = 0.0,
    ):
        super().__init__(
            unet=unet,
            scheduler=scheduler,
            likelihood_step_scheduler=likelihood_step_scheduler,
            forward_operator=forward_operator,
        )
        assert isinstance(
            scheduler, FlowMatchingScheduler
        ), "RED-diff does not support flow matching schedulers"
        self.sigma_y = sigma_y
        self.lr = lr
        self.sigma_x0 = sigma_x0
        self.cond_awd = cond_awd
        self.denoise_term_weight = denoise_term_weight
        self.grad_term_weight = grad_term_weight
        self.obs_weight = obs_weight

    def __call__(
        self,
        measurements: torch.Tensor,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        num_inference_steps: int = 100,
        output_type: Optional[str] = None,  # "pil",
        return_dict: bool = True,
    ) -> Union[ImagePipelineOutput, Tuple]:

        self.scheduler.set_timesteps(num_inference_steps)
        # Init x0 using pseudo-inverse of measurements y
        x = self.forward_operator.H_pinv(measurements).detach()

        # optimizer
        mu = torch.autograd.Variable(x, requires_grad=True)
        optimizer = torch.optim.Adam(
            [mu], lr=self.lr, betas=(0.9, 0.99), weight_decay=0.0
        )

        for t in self.progress_bar(self.scheduler.timesteps):
            sigma_x0 = self.sigma_x0  # 0.0001
            noise_x0 = torch.randn_like(mu)
            noise_xt = torch.randn_like(mu)

            x0_pred = mu + sigma_x0 * noise_x0
            xt = self.scheduler.add_noise(x0_pred, noise_xt, t)

            xt = self.vec_to_img(xt)
            et = self.unet(xt, t).sample.detach()
            x0_pred = self.scheduler.step(
                et, t, xt, generator=generator
            ).pred_original_sample
            et = self.img_to_vec(et)
            x0_pred = self.img_to_vec(x0_pred)

            e_obs = measurements - self.forward_operator.H(x0_pred)
            loss_obs = (e_obs**2).mean() / 2
            loss_noise = torch.mul((et - noise_xt).detach(), x0_pred).mean()

            snr_inv = (
                1 - self.scheduler.alphas_cumprod[0]
            ).sqrt() / self.scheduler.alphas_cumprod[
                0
            ].sqrt()  # 1d torch tensor

            if self.denoise_term_weight == "linear":
                snr_inv = snr_inv
            elif self.denoise_term_weight == "sqrt":
                snr_inv = torch.sqrt(snr_inv)
            elif self.denoise_term_weight == "square":
                snr_inv = torch.square(snr_inv)
            elif self.denoise_term_weight == "log":
                snr_inv = torch.log(snr_inv + 1.0)
            elif self.denoise_term_weight == "trunc_linear":
                snr_inv = torch.clip(snr_inv, max=1.0)
            elif self.denoise_term_weight == "power2over3":
                snr_inv = torch.pow(snr_inv, 2 / 3)
            elif self.denoise_term_weight == "const":
                snr_inv = torch.pow(snr_inv, 0.0)

            w_t = self.grad_term_weight * snr_inv  # 0.25
            v_t = self.obs_weight

            loss = w_t * loss_noise + v_t * loss_obs

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        image = self.vec_to_img(mu.detach())
        image = image.clamp(-1, 1)

        if output_type == "pil":
            image = self.numpy_to_pil(image.numpy())

        if not return_dict:
            return (image,)

        return ImagePipelineOutput(images=image)
