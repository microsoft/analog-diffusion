"""
Implements conditional flow matching with an Euler solver using the Huggingface diffusers API.
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union
from abc import ABC, abstractmethod

import numpy as np
import torch

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.utils import BaseOutput
from diffusers.utils.torch_utils import randn_tensor
from diffusers.schedulers.scheduling_utils import SchedulerMixin

from diffusers import DDPMScheduler, EulerDiscreteScheduler

from adm.utils.ot_utils import OTPlanSampler


@dataclass
class FlowSchedulerOutput(BaseOutput):
    """
    Output class for the scheduler's `step` function output.

    Args:
        prev_sample (`torch.Tensor` of shape `(batch_size, num_channels, height, width)` for images):
            Computed sample `(x_{t-1})` of previous timestep. `prev_sample` should be used as next model input in the
            denoising loop.
        pred_original_sample (`torch.Tensor` of shape `(batch_size, num_channels, height, width)` for images):
            The predicted denoised sample `(x_{0})` based on the model output from the current timestep.
            `pred_original_sample` can be used to preview progress or for guidance.
    """

    prev_sample: torch.Tensor
    pred_original_sample: Optional[torch.Tensor] = None


class FlowMatchingScheduler(SchedulerMixin, ConfigMixin, ABC):
    """
    Optimal transport path flow matching scheduler base class.

    This model inherits from [`SchedulerMixin`] and [`ConfigMixin`]. Check the superclass documentation for the generic
    methods the library implements for all schedulers such as loading and saving.

    Args:
        num_train_timesteps (`int`, defaults to 1000):
            The number of diffusion steps to train the model.
        variance_type (`str`, defaults to `"fixed_small"`):
            Clip the variance when adding noise to the denoised sample. Choose from `fixed_small`, `fixed_small_log`,
            `fixed_large`, `fixed_large_log`, `learned` or `learned_range`.
        clip_sample (`bool`, defaults to `True`):
            Clip the predicted sample for numerical stability.
        clip_sample_range (`float`, defaults to 1.0):
            The maximum magnitude for sample clipping. Valid only when `clip_sample=True`.
        prediction_type (`str`, defaults to `epsilon`, *optional*):
            Prediction type of the scheduler function; can be `epsilon` (predicts the noise of the diffusion process),
            `sample` (directly predicts the noisy sample`) or `v_prediction` (see section 2.4 of [Imagen
            Video](https://imagen.research.google/video/paper.pdf) paper).
        thresholding (`bool`, defaults to `False`):
            Whether to use the "dynamic thresholding" method. This is unsuitable for latent-space diffusion models such
            as Stable Diffusion.
        dynamic_thresholding_ratio (`float`, defaults to 0.995):
            The ratio for the dynamic thresholding method. Valid only when `thresholding=True`.
        sample_max_value (`float`, defaults to 1.0):
            The threshold value for dynamic thresholding. Valid only when `thresholding=True`.
        timestep_spacing (`str`, defaults to `"leading"`):
            The way the timesteps should be scaled. Refer to Table 2 of the [Common Diffusion Noise Schedules and
            Sample Steps are Flawed](https://huggingface.co/papers/2305.08891) for more information.
        steps_offset (`int`, defaults to 0):
            An offset added to the inference steps, as required by some model families.
    """

    @register_to_config
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        variance_type: str = "fixed_small",
        clip_sample: bool = True,
        prediction_type: str = "epsilon",
        thresholding: bool = False,
        dynamic_thresholding_ratio: float = 0.995,
        clip_sample_range: float = 1.0,
        sample_max_value: float = 1.0,
        timestep_spacing: str = "leading",
        steps_offset: int = 0,
        # New args
        sigma_min: float = 0.0,
        minibatch_ot_sampler: Optional[
            str
        ] = None,  #  ["exact", "sinkhorn", "unbalanced", "partial"]
        **kwargs
    ):
        # standard deviation of the initial noise distribution
        self.init_noise_sigma = 1.0

        # setable values
        self.custom_timesteps = False
        self.num_inference_steps = None
        self.timesteps = torch.from_numpy(np.linspace(0, 1, num_train_timesteps).copy())
        self.dt = 1.0 / num_train_timesteps

        self.variance_type = variance_type
        if minibatch_ot_sampler is not None:
            self.ot_sampler = OTPlanSampler(method=minibatch_ot_sampler)
        else:
            self.ot_sampler = None

    def set_timesteps(
        self,
        num_inference_steps: Optional[int] = None,
        device: Union[str, torch.device] = None,
        timesteps: Optional[List[int]] = None,
    ):
        """
        Set timesteps at inference time.
        """
        self.num_inference_steps = num_inference_steps
        self.timesteps = (
            torch.from_numpy(
                np.linspace(0, 1, num_inference_steps, endpoint=False).copy()
            )
            .to(device)
            .float()
        )
        self.dt = 1.0 / num_inference_steps

    def _threshold_sample(self, sample: torch.Tensor) -> torch.Tensor:
        """
        "Dynamic thresholding: At each sampling step we set s to a certain percentile absolute pixel value in xt0 (the
        prediction of x_0 at timestep t), and if s > 1, then we threshold xt0 to the range [-s, s] and then divide by
        s. Dynamic thresholding pushes saturated pixels (those near -1 and 1) inwards, thereby actively preventing
        pixels from saturation at each step. We find that dynamic thresholding results in significantly better
        photorealism as well as better image-text alignment, especially when using very large guidance weights."

        https://arxiv.org/abs/2205.11487
        """
        dtype = sample.dtype
        batch_size, channels, *remaining_dims = sample.shape

        if dtype not in (torch.float32, torch.float64):
            sample = (
                sample.float()
            )  # upcast for quantile calculation, and clamp not implemented for cpu half

        # Flatten sample for doing quantile calculation along each image
        sample = sample.reshape(batch_size, channels * np.prod(remaining_dims))

        abs_sample = sample.abs()  # "a certain percentile absolute pixel value"

        s = torch.quantile(abs_sample, self.config.dynamic_thresholding_ratio, dim=1)
        s = torch.clamp(
            s, min=1, max=self.config.sample_max_value
        )  # When clamped to min=1, equivalent to standard clipping to [-1, 1]
        s = s.unsqueeze(1)  # (batch_size, 1) because clamp will broadcast along dim=0
        sample = (
            torch.clamp(sample, -s, s) / s
        )  # "we threshold xt0 to the range [-s, s] and then divide by s"

        sample = sample.reshape(batch_size, channels, *remaining_dims)
        sample = sample.to(dtype)

        return sample

    @abstractmethod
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
                Whether or not to return a [`fmps.schedulers.scheduling_otflow.FlowSchedulerOutput`] or `tuple`.

        Returns:
            [`fmps.schedulers.scheduling_otflow.FlowSchedulerOutput`] or `tuple`:
                If return_dict is `True`, [`fmps.schedulers.scheduling_otflow.FlowSchedulerOutput`] is returned, otherwise a
                tuple is returned where the first element is the sample tensor.

        """

    def add_noise_and_get_target(
        self,
        clean_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.IntTensor,
    ) -> torch.Tensor:
        """
        Adds noise to clean samples and returns noisy samples and target vector field.
        This is the flow matching equivalent of HF diffusers `add_noise` but also returns the target vector field.
        """
        assert timesteps.dtype == torch.float, "Timesteps should be a float tensor."
        assert (
            min(timesteps) >= 0 and max(timesteps) <= 1.0
        ), "Timesteps should be between 0 and 1."

        # Switching to flow matching notation for improved readability
        x0 = noise
        x1 = clean_samples
        ts = timesteps.reshape([-1] + [1] * (x1.dim() - 1))

        # Reorder noise according to OT plan
        if self.ot_sampler is not None:
            x0, x1 = self.ot_sampler.sample_plan(x0, x1)

        # Mean of gaussian xt
        mu_t = ts * x1 + (1 - ts) * x0
        # Noisy sample x_t ~ N(mu_t, sigma_min^2)
        x_t = mu_t + self.config.sigma_min * torch.randn_like(x0)
        # Conditional flow
        u_t = x1 - x0

        noisy_samples = x_t
        return noisy_samples, u_t

    def __len__(self):
        return self.config.num_train_timesteps


class EulerFlowScheduler(FlowMatchingScheduler):
    """
    Implements optimal transport flow matching using Euler's method for solving the flow ODE.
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
                Whether or not to return a [`fmps.schedulers.scheduling_otflow.FlowSchedulerOutput`] or `tuple`.

        Returns:
            [`fmps.schedulers.scheduling_otflow.FlowSchedulerOutput`] or `tuple`:
                If return_dict is `True`, [`fmps.schedulers.scheduling_otflow.FlowSchedulerOutput`] is returned, otherwise a
                tuple is returned where the first element is the sample tensor.

        """
        assert (
            timestep < 1.0
        ), "Timestep should be less than 1.0. You are trying to integrate the flow ODE beyond t=1."

        # Euler step
        next_sample = sample + self.dt * model_output

        # 3. Clip or threshold x(t+dt)
        if self.config.thresholding:
            next_sample = self._threshold_sample(next_sample)
        elif self.config.clip_sample:
            next_sample = next_sample.clamp(
                -self.config.clip_sample_range, self.config.clip_sample_range
            )

        if not return_dict:
            return next_sample, None

        return FlowSchedulerOutput(prev_sample=next_sample)


class HeunFlowScheduler(FlowMatchingScheduler):
    """
    Implements optimal transport flow matching using Heun's method for solving the flow ODE.

    Heun's method (also known as the improved Euler or explicit trapezoidal method) is a
    second-order Runge-Kutta method that uses two model evaluations per step:
        1. First call: Compute Euler prediction, store state, return predicted sample
        2. Second call: Use both derivatives to compute the averaged update

    The step function must be called twice per timestep - the first call returns the
    Euler-predicted sample (for re-evaluation by the model at t+dt), and the second call
    returns the final Heun update.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # State variables for two-phase Heun stepping
        self._heun_step_index = (
            0  # 0 = first call (Euler prediction), 1 = second call (Heun correction)
        )
        self._prev_sample = None  # Store original sample for second phase
        self._prev_derivative = None  # Store first derivative (k1) for second phase

    def set_timesteps(
        self,
        num_inference_steps: Optional[int] = None,
        device: Union[str, torch.device] = None,
        timesteps: Optional[List[int]] = None,
    ):
        """
        Set timesteps at inference time. Each timestep appears twice for Heun's two-phase method.
        """
        super().set_timesteps(num_inference_steps, device, timesteps)
        # Reset state when setting new timesteps
        self._heun_step_index = 0
        self._prev_sample = None
        self._prev_derivative = None

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
        generator=None,
        return_dict: bool = True,
    ) -> Tuple[torch.Tensor, Optional[BaseOutput]]:
        """
        Predict the sample from the previous timestep using Heun's method.

        This function must be called twice per actual timestep:
        - First call: Returns Euler-predicted sample at t+dt for model re-evaluation
        - Second call: Returns the final Heun-corrected sample using both derivatives

        Args:
            model_output (`torch.Tensor`):
                The direct output from learned diffusion model (velocity field).
            timestep (`float`):
                The current discrete timestep in the diffusion chain.
            sample (`torch.Tensor`):
                A current instance of a sample created by the diffusion process.
            generator (`torch.Generator`, *optional*):
                A random number generator.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`FlowSchedulerOutput`] or `tuple`.

        Returns:
            [`FlowSchedulerOutput`] or `tuple`:
                If return_dict is `True`, [`FlowSchedulerOutput`] is returned, otherwise a
                tuple is returned where the first element is the sample tensor.
        """
        assert (
            timestep < 1.0
        ), "Timestep should be less than 1.0. You are trying to integrate the flow ODE beyond t=1."

        # Reset state if starting a new inference run (first timestep)
        if timestep == self.timesteps[0]:
            self._heun_step_index = 0
            self._prev_sample = None
            self._prev_derivative = None

        if self._heun_step_index == 0:
            # Phase 1: Euler prediction step
            # k1 = f(t, x_t) = model_output
            # x_predicted = x_t + dt * k1

            self._prev_sample = sample
            self._prev_derivative = model_output

            # Euler prediction for re-evaluation at t + dt
            predicted_sample = sample + self.dt * model_output

            self._heun_step_index = 1

            if not return_dict:
                return predicted_sample, None
            return FlowSchedulerOutput(prev_sample=predicted_sample)

        else:
            # Phase 2: Heun correction step
            # k2 = f(t + dt, x_predicted) = model_output (evaluated at predicted sample)
            # x_{t+dt} = x_t + dt * (k1 + k2) / 2

            k1 = self._prev_derivative
            k2 = model_output

            next_sample = self._prev_sample + self.dt * (k1 + k2) / 2

            # Reset state for next timestep
            self._heun_step_index = 0
            self._prev_sample = None
            self._prev_derivative = None

            # Apply thresholding or clipping
            if self.config.thresholding:
                next_sample = self._threshold_sample(next_sample)
            elif self.config.clip_sample:
                next_sample = next_sample.clamp(
                    -self.config.clip_sample_range, self.config.clip_sample_range
                )

            if not return_dict:
                return next_sample, None

            return FlowSchedulerOutput(prev_sample=next_sample)
