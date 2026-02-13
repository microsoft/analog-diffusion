from typing import Optional, Tuple
import torch

from diffusers.utils import BaseOutput

from adm.schedulers.scheduling_flow_matching import (
    FlowMatchingScheduler,
    FlowSchedulerOutput,
    EulerFlowScheduler,
)


class PartiallyMergedEulerFlowScheduler(FlowMatchingScheduler):
    """
    Euler flow scheduler partially absorbed into model predicton.
    Implements: x_t-1 = x_t + f(x_t, t)
    """

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
        generator=None,
        return_dict: bool = True,
    ) -> Tuple[torch.Tensor, Optional[BaseOutput]]:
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

        prev_sample = sample + model_output

        if self.config.clip_sample:
            prev_sample = prev_sample.clamp(
                -self.config.clip_sample_range, self.config.clip_sample_range
            )

        if not return_dict:
            return (prev_sample,)

        return FlowSchedulerOutput(prev_sample=prev_sample, pred_original_sample=None)

    def add_noise_and_get_target(self, clean_samples, noise, timesteps):
        noisy_samples, u_t = super().add_noise_and_get_target(
            clean_samples, noise, timesteps
        )
        target = self.dt * u_t
        return noisy_samples, target


class MergedEulerFlowScheduler(FlowMatchingScheduler):
    """
    Euler flow scheduler fully absorbed into model prediciton.
    Implements: x_t-1 = f(x_t, t)
    """

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
        generator=None,
        return_dict: bool = True,
    ) -> Tuple[torch.Tensor, Optional[BaseOutput]]:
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
            generator (`torch.Generator`, *optio5nal*):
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

        return FlowSchedulerOutput(prev_sample=prev_sample, pred_original_sample=None)

    def add_noise_and_get_target(self, clean_samples, noise, timesteps):
        noisy_samples, u_t = super().add_noise_and_get_target(
            clean_samples, noise, timesteps
        )
        target = noisy_samples + self.dt * u_t
        return noisy_samples, target


class ImplicitEulerFlowSchedulerAOC(EulerFlowScheduler):
    """
    Implicit Euler flow scheduler.
    Implements numerical solution of: x_t-1 = x_t + \tau f(x_t-1, t)
    """

    def __init__(self, model: torch.nn.Module, euler_selfiters: int, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.euler_selfiters = euler_selfiters

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
        generator=None,
        return_dict: bool = True,
    ) -> Tuple[torch.Tensor, Optional[BaseOutput]]:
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
            generator (`torch.Generator`, *optio5nal*):
                A random number generator.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~schedulers.scheduling_ddim.DDIMSchedulerOutput`] or `tuple`.

        Returns:
            [`~schedulers.scheduling_ddim.DDIMSchedulerOutput`] or `tuple`:
                If return_dict is `True`, [`~schedulers.scheduling_ddim.DDIMSchedulerOutput`] is returned, otherwise a
                tuple is returned where the first element is the sample tensor.

        """

        # Eval L layer AOC model (L iters) * number of iters for implicit Euler + 1 for Christos
        iters = (self.model.config.self_iters * self.euler_selfiters) + 1
        prev_sample = self.model(
            sample,
            timestep,
            conditioning=sample,
            self_iters=iters,
            dt=self.dt,
            explicit=self.euler_selfiters == 1,
        )

        if self.config.clip_sample:
            prev_sample = prev_sample.clamp(
                -self.config.clip_sample_range, self.config.clip_sample_range
            )

        if not return_dict:
            return (prev_sample,)

        return FlowSchedulerOutput(prev_sample=prev_sample, pred_original_sample=None)


class ImplicitMergedEulerFlowSchedulerAOC(MergedEulerFlowScheduler):
    """
    Implicit Euler flow scheduler.
    Implements numerical solution of: x_t-1 = f(x_t-1, t).
    Merging the scheduler and the model is necessary due to scale dependence of the AOC equation.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        euler_selfiters: int,
        future_time: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.model = model
        self.euler_selfiters = euler_selfiters
        self.future_time = future_time

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
        generator=None,
        return_dict: bool = True,
    ) -> Tuple[torch.Tensor, Optional[BaseOutput]]:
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
            generator (`torch.Generator`, *optio5nal*):
                A random number generator.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~schedulers.scheduling_ddim.DDIMSchedulerOutput`] or `tuple`.

        Returns:
            [`~schedulers.scheduling_ddim.DDIMSchedulerOutput`] or `tuple`:
                If return_dict is `True`, [`~schedulers.scheduling_ddim.DDIMSchedulerOutput`] is returned, otherwise a
                tuple is returned where the first element is the sample tensor.

        """

        if self.future_time:
            timestep = min(timestep + self.dt, 1.0)

        # Eval L layer AOC model (L iters) * number of iters for implicit Euler + 1 for Christos
        iters = (self.model.config.self_iters * self.euler_selfiters) + 1
        prev_sample = self.model(
            sample,
            timestep,
            conditioning=sample,
            self_iters=iters,
            explicit=self.euler_selfiters == 1,
        )

        if self.config.clip_sample:
            prev_sample = prev_sample.clamp(
                -self.config.clip_sample_range, self.config.clip_sample_range
            )

        if not return_dict:
            return (prev_sample,)

        return FlowSchedulerOutput(prev_sample=prev_sample, pred_original_sample=None)
