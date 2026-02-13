"""
Implement DDRM as a pipeline. Copied from https://github.com/NVlabs/RED-diff/blob/master/algos/ddrm.py
"""

from typing import Optional, Union, List, Tuple
import math
import torch
import torch.nn.functional as F
from diffusers.utils.torch_utils import randn_tensor

from diffusers.pipelines import ImagePipelineOutput

from adm.inverse_problems.pipelines.pipeline_inverse_problems import (
    InverseProblemPipeline,
)
from adm.inverse_problems.forward_operators.abstract_forward_operator import (
    ForwardOperator,
)
from adm.inverse_problems.utils.stepsize_schedulers import LikelihoodStepSizeScheduler


class DDRMPipeline(InverseProblemPipeline):
    """
    Pipeline for denoising diffusion restoration models (DDRM).
    DDRM works in the Variance Exploding (VE) regime, however, the model here is expected to be a Variance Preserving (VP) model (DDPM/DDIM).
    The transformation from VP to VE and back is done internally.
    """

    def __init__(
        self,
        unet: torch.nn.Module,
        scheduler,
        likelihood_step_scheduler: LikelihoodStepSizeScheduler,
        forward_operator: ForwardOperator,
        sigma_y: Optional[float] = None,
        eta: Optional[float] = None,
        eta_b: Optional[float] = None,
    ):
        super().__init__(
            unet=unet,
            scheduler=scheduler,
            likelihood_step_scheduler=likelihood_step_scheduler,
            forward_operator=forward_operator,
        )
        assert not isinstance(
            scheduler, FlowMatchingScheduler
        ), "DDRM does not support flow matching schedulers"
        self._is_not_none(sigma_y, eta, eta_b)
        self.sigma_y = sigma_y
        self.eta = eta
        self.eta_b = eta_b

    def __call__(
        self,
        measurements: torch.Tensor,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        num_inference_steps: int = 100,
        output_type: Optional[str] = None,  # "pil",
        return_dict: bool = True,
    ) -> Union[ImagePipelineOutput, Tuple]:
        """
        Overrides call function with DDRM
        """

        with torch.no_grad():
            bs = measurements.size(0)
            num_pixels = math.prod(self.forward_operator.img_shape)
            device = measurements.device
            self.scheduler.set_timesteps(num_inference_steps)
            timesteps = self.scheduler.timesteps.to(device)
            alphas_cumprod = self.scheduler.alphas_cumprod.to(device)

            x = randn_tensor(
                (bs, num_pixels),
                generator=generator,
                device=self.unet.device,
                dtype=self.unet.dtype,
            )
            # setup vectors used in the algorithm
            singulars = self.forward_operator.singulars()
            Sigma = torch.zeros(num_pixels, device=device)

            # TODO: a hack for free form inpainting, can use batch size of 1 only.
            singulars = singulars.view(-1)
            #

            Sigma[: singulars.shape[0]] = singulars
            Ut_y = self.forward_operator.Ut(measurements)
            Sig_inv_U_t_y = Ut_y / singulars[: Ut_y.shape[-1]]

            # initialize x_T as given in the paper
            alpha_T = alphas_cumprod[-1]
            sigma_T = (1 - alpha_T).sqrt() / alpha_T.sqrt()
            # if s_i = 0 or resulting variance negative use sigma_T^2 as variance
            large_singulars_index = torch.where(singulars * sigma_T > self.sigma_y)[
                0
            ]  # 0th entry of a tuple of length 1
            inv_singulars_and_zero = torch.zeros(num_pixels).to(device)
            inv_singulars_and_zero[large_singulars_index] = (
                self.sigma_y / singulars[large_singulars_index]
            )
            inv_singulars_and_zero = inv_singulars_and_zero.view(1, -1)

            # implement p(x_T | x_0, y) as given in the paper
            # if eigenvalue is too small, we just treat it as zero (only for init)
            init_y_bar = torch.zeros(bs, num_pixels).to(device)
            init_y_bar[:, large_singulars_index] = Ut_y[
                :, large_singulars_index
            ] / singulars[large_singulars_index].view(1, -1)
            std_T = sigma_T.view(-1, 1) ** 2 - inv_singulars_and_zero**2
            std_T = std_T.clamp_min(0.0).sqrt()
            init_y_bar = init_y_bar + std_T * x
            # Normalizes init_y to standard normal (in s=0 case) as unet expects standard normal input for x_T (VE uses sigma_T -> infty instead)
            init_y_bar = init_y_bar / sigma_T

            # setup iteration variables in VP convention, xt = xt_bar in paper
            x_t_vp = self.forward_operator.V(init_y_bar)
            timesteps_minus1 = list(timesteps)[1:] + [0]

            for i in self.progress_bar(range(len(timesteps))):
                t = timesteps[i]
                tm1 = timesteps_minus1[i]
                alpha_t = alphas_cumprod[t]
                alpha_tm1 = alphas_cumprod[tm1]

                x_t_input = self.vec_to_img(x_t_vp)
                t_input = t * torch.ones(bs, device=device)

                # Model is assumed to be VP, i.e., DDPM/DDIM although DDRM works internally with VE
                eps_t = self.unet(x_t_input, t_input).sample
                eps_t = self.img_to_vec(eps_t)

                sigma_t = (1 - alpha_t).sqrt() / alpha_t.sqrt()
                sigma_tm1 = (1 - alpha_tm1).sqrt() / alpha_tm1.sqrt()

                # Variance exploding (VE)-based x0 prediction (Appendix B)
                x_t_ve = x_t_vp / alpha_t.sqrt()
                x0_pred = x_t_ve - sigma_t * eps_t

                Vt_x_0 = self.forward_operator.Vt(x0_pred)
                SVt_x_0 = (Vt_x_0 * Sigma)[:, : Ut_y.shape[1]]

                falses = torch.zeros(
                    Vt_x_0.shape[1] - singulars.shape[0],
                    dtype=torch.bool,
                    device=x_t_vp.device,
                )
                larger_diff_noise = singulars * sigma_tm1 >= self.sigma_y
                smaller_diff_noise = singulars * sigma_tm1 < self.sigma_y
                cond_before = torch.hstack((larger_diff_noise, falses))
                cond_after = torch.hstack((smaller_diff_noise, falses))

                std_cases_12 = sigma_tm1 * self.eta
                factor_cases_12 = torch.sqrt(sigma_tm1**2 - std_cases_12**2)
                effective_std_case_3 = torch.sqrt(
                    sigma_tm1**2
                    - self.sigma_y**2
                    / singulars[larger_diff_noise] ** 2
                    * (self.eta_b**2)
                )

                # missing pixels (case 1: s_i = 0 eq.(8))
                Vt_x_tm1_ve = (
                    Vt_x_0
                    + factor_cases_12 * self.forward_operator.Vt(eps_t)
                    + std_cases_12 * torch.randn_like(Vt_x_0)
                )

                # less noisy than y (after) (case 2)
                Vt_x_tm1_ve[:, cond_after] = (
                    Vt_x_0[:, cond_after]
                    + factor_cases_12
                    * ((Ut_y - SVt_x_0) / self.sigma_y)[:, smaller_diff_noise]
                    + std_cases_12 * torch.randn_like(Vt_x_0[:, cond_after])
                )

                # noisier than y (before) (case 3)
                Vt_x_tm1_ve[:, cond_before] = (
                    Sig_inv_U_t_y[:, larger_diff_noise] * self.eta_b
                    + (1 - self.eta_b) * Vt_x_0[:, cond_before]
                    + effective_std_case_3
                    * torch.randn_like(Ut_y)[:, larger_diff_noise]
                )

                # aggregate all 3 cases and give next prediction
                x_tm1_ve = self.forward_operator.V(Vt_x_tm1_ve)

                # go back to variance preserving (VP) form
                x_tm1_vp = (alpha_tm1.sqrt() * x_tm1_ve).view(*x.shape)
                x_t_vp = x_tm1_vp

            image = self.vec_to_img(x_tm1_vp)
            image = image.clamp(-1, 1)

            if output_type == "pil":
                image = self.numpy_to_pil(image.numpy())

            if not return_dict:
                return (image,)

            return ImagePipelineOutput(images=image)
