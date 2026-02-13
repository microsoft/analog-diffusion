from diffusers import DDIMScheduler, DDPMScheduler
from diffusers.schedulers.scheduling_ddim import DDIMSchedulerOutput
from diffusers.utils.torch_utils import randn_tensor
from typing import Tuple, Union, Optional
import torch


class PartiallyMergedDDIMScheduler(DDIMScheduler):
    """
    DDIM scheduler where parts of the scheduler are absorbed into the model prediction.
    Implements: x_t-1 = alpha x_t + f(x_t, t)
    """

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
        generator=None,
        return_dict: bool = True,
    ) -> Union[DDIMSchedulerOutput, Tuple]:
        """
        Predict the sample from the previous timestep by reversing the SDE. This function propagates the diffusion
        process from the learned model outputs (most often the predicted noise).

        Args:
            model_output (`torch.Tensor`):
                The direct output from learned diffusion model.
            timestep (`float`):
                The current discrete timestep in the diffusion chain.
            sample (`torch.Tensor`):
                A current instance of a sample created by the diffusion process.
            generator (`torch.Generator`, *optional*):
                A random number generator.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~schedulers.scheduling_ddim.DDIMSchedulerOutput`] or `tuple`.

        Returns:
            [`~schedulers.scheduling_ddim.DDIMSchedulerOutput`] or `tuple`:
                If return_dict is `True`, [`~schedulers.scheduling_ddim.DDIMSchedulerOutput`] is returned, otherwise a
                tuple is returned where the first element is the sample tensor.

        """
        if self.num_inference_steps is None:
            raise ValueError(
                "Number of inference steps is 'None', you need to run 'set_timesteps' after creating the scheduler"
            )

        # See formulas (12) and (16) of DDIM paper https://arxiv.org/pdf/2010.02502.pdf
        # Ideally, read DDIM paper in-detail understanding

        # Notation (<variable name> -> <name in paper>
        # - pred_sample_direction -> "direction pointing to x_t"
        # - pred_prev_sample -> "x_t-1"

        # 1. get previous step value (=t-1)
        prev_timestep = (
            timestep - self.config.num_train_timesteps // self.num_inference_steps
        )

        # 2. compute alphas, betas
        alpha_prod_t = self.alphas_cumprod[timestep]
        alpha_prod_t_prev = (
            self.alphas_cumprod[prev_timestep]
            if prev_timestep >= 0
            else self.final_alpha_cumprod
        )

        prev_sample = (alpha_prod_t_prev / alpha_prod_t) ** (
            0.5
        ) * sample + model_output

        if self.config.clip_sample:
            prev_sample = prev_sample.clamp(
                -self.config.clip_sample_range, self.config.clip_sample_range
            )

        if not return_dict:
            return (prev_sample,)

        return DDIMSchedulerOutput(prev_sample=prev_sample, pred_original_sample=None)

    def get_absorbed_beta(self, timesteps):
        """
        Returns the coefficient of the model output in the DDIM scheduler.
        """
        prev_timestep = (
            timesteps - self.config.num_train_timesteps // self.num_inference_steps
        )
        alphas_cumprod = self.alphas_cumprod.to(timesteps.device)
        alpha_prod_t = alphas_cumprod[timesteps]
        alpha_prod_t_prev = torch.where(
            prev_timestep >= 0,
            alphas_cumprod[prev_timestep],
            self.final_alpha_cumprod.to(timesteps.device),
        )
        beta_t = (1 - alpha_prod_t_prev) ** (0.5) - (
            alpha_prod_t_prev * (1 - alpha_prod_t) / alpha_prod_t
        ) ** (0.5)
        beta_t = beta_t[:, None, None, None]
        return beta_t

    def add_noise_and_get_target(self, clean_samples, noise, timesteps):
        """
        Adapts the standard `add_noise` method to output the prediction target for the AOC scheduler, which absorbs some terms.
        """

        noisy_samples = self.add_noise(clean_samples, noise, timesteps)

        absorbed_beta_t = self.get_absorbed_beta(timesteps)

        # make beta_t shape [bs, dim1, ...,dimN] (otherwise get broadcasting errors)
        absorbed_beta_t = absorbed_beta_t.reshape(
            [-1] + (clean_samples.dim() - 1) * [1]
        )

        target = absorbed_beta_t * noise
        return noisy_samples, target


class MergedDDIMScheduler(PartiallyMergedDDIMScheduler):
    """
    DDIM Scheduler where the whole scheduler is absorbed into the model prediction.
    Implements: x_t-1 = f(x_t, t)
    """

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
        generator=None,
        return_dict: bool = True,
    ) -> Union[DDIMSchedulerOutput, Tuple]:
        """
        Predict the sample from the previous timestep by reversing the SDE. This function propagates the diffusion
        process from the learned model outputs (most often the predicted noise).

        Args:
            model_output (`torch.Tensor`):
                The direct output from learned diffusion model.
            timestep (`float`):
                The current discrete timestep in the diffusion chain.
            sample (`torch.Tensor`):
                A current instance of a sample created by the diffusion process.
            generator (`torch.Generator`, *optional*):
                A random number generator.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~schedulers.scheduling_ddim.DDIMSchedulerOutput`] or `tuple`.

        Returns:
            [`~schedulers.scheduling_ddim.DDIMSchedulerOutput`] or `tuple`:
                If return_dict is `True`, [`~schedulers.scheduling_ddim.DDIMSchedulerOutput`] is returned, otherwise a
                tuple is returned where the first element is the sample tensor.

        """
        if self.num_inference_steps is None:
            raise ValueError(
                "Number of inference steps is 'None', you need to run 'set_timesteps' after creating the scheduler"
            )

        prev_sample = model_output

        if self.config.clip_sample:
            prev_sample = prev_sample.clamp(
                -self.config.clip_sample_range, self.config.clip_sample_range
            )

        if not return_dict:
            return (prev_sample,)

        return DDIMSchedulerOutput(prev_sample=prev_sample, pred_original_sample=None)

    def add_noise_and_get_target(self, clean_samples, noise, timesteps):
        """
        Adapts the standard `add_noise` method to output the prediction target for the AOC scheduler, which absorbs some terms.
        """

        noisy_samples = self.add_noise(clean_samples, noise, timesteps)

        absorbed_alpha_t = self.get_absorbed_alpha(timesteps)
        absorbed_beta_t = self.get_absorbed_beta(timesteps)

        absorbed_alpha_t = absorbed_alpha_t.reshape(
            [-1] + (clean_samples.dim() - 1) * [1]
        )

        # make beta_t shape [bs, dim1, ...,dimN] (otherwise get broadcasting errors)
        absorbed_beta_t = absorbed_beta_t.reshape(
            [-1] + (clean_samples.dim() - 1) * [1]
        )

        target = absorbed_alpha_t * noisy_samples + absorbed_beta_t * noise
        return noisy_samples, target

    def get_absorbed_alpha(self, timesteps):
        """
        Returns the coefficient of the previous sample in the DDIM scheduler which is absorbed into the model prediction.
        """
        prev_timestep = (
            timesteps - self.config.num_train_timesteps // self.num_inference_steps
        )
        alphas_cumprod = self.alphas_cumprod.to(timesteps.device)
        alpha_prod_t = alphas_cumprod[timesteps]
        alpha_prod_t_prev = torch.where(
            prev_timestep >= 0,
            alphas_cumprod[prev_timestep],
            self.final_alpha_cumprod.to(timesteps.device),
        )
        absorbed_alpha = (alpha_prod_t_prev / alpha_prod_t) ** (0.5)
        return absorbed_alpha
