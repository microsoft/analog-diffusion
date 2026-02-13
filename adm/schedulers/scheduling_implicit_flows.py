"""
Implicit flow matching schedulers. The fixed point search is based on `torchdeq` a library for fixed-point models.
Check out possible arguments here: https://torchdeq.readthedocs.io/en/latest/torchdeq/solver.html
"""

from typing import Optional, Tuple
import torch
from collections import defaultdict

from diffusers.utils import BaseOutput

from adm.schedulers.scheduling_flow_matching import (
    FlowMatchingScheduler,
    FlowSchedulerOutput,
    EulerFlowScheduler,
)
from torchdeq.solver import (
    get_solver,
)  # import get_deq, torchdeq.solver.get_solver(key)
from adm.models.eval_model import eval_model


class ImplicitEulerFlowScheduler(EulerFlowScheduler):
    """
    Implicit Euler flow scheduler.
    Implements numerical solution of: x_t-1 = x_t + \tau f(x_t-1, t)
    """

    def __init__(
        self,
        model: torch.nn.Module,
        fp_solver: dict,
        future_time: bool = True,
        warm_start: bool = False,
        converged_only: bool = False,
        damping: float = 1.0,  # 1.0 = no damping, 0.5 = heavy damping
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model = model
        self.fp_solver = get_solver(fp_solver["name"])
        self.solver_kwargs = fp_solver["args"]
        self.future_time = future_time
        self.warm_start = warm_start
        self.converged_only = converged_only
        self.damping = damping

    def step(
        self,
        model_output: torch.Tensor,
        timestep: float,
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
                The current timestep in the flow chain.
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

        self.solver_stats = []
        self.trace = []

        if self.future_time:
            timestep_prev = timestep
            timestep = min(timestep + self.dt, 1.0)
        else:
            timestep_prev = timestep

        def euler_fp_iter(x):
            x_prev = x.clone()
            model_output = eval_model(self.model, x, timestep, None)

            x_new = sample + self.dt * model_output
            # Apply damping: x = damping * x_new + (1 - damping) * x_prev
            x = self.damping * x_new + (1 - self.damping) * x_prev
            self.trace.append(torch.norm(x - x_prev).item() / x.shape[0])
            return x

        # Warm-start: use explicit Euler step as initial guess (much better than sample.clone())
        if self.warm_start:
            with torch.no_grad():
                model_output_init = eval_model(self.model, sample, timestep_prev, None)
                x_init = sample + self.dt * model_output_init
        else:
            x_init = sample.clone()

        prev_sample, _, solver_stats = self.fp_solver(
            euler_fp_iter, x_init, **self.solver_kwargs
        )

        if self.converged_only:
            not_converged = torch.where(
                solver_stats["abs_lowest"] > self.solver_kwargs["tol"]
            )
            prev_sample[not_converged] = x_init[not_converged]
            if len(not_converged[0]) == prev_sample.shape[0]:
                print(f"Warning: Nothing converged, running explicit Euler step.")

        self.solver_stats.append(solver_stats)

        if self.config.clip_sample:
            prev_sample = prev_sample.clamp(
                -self.config.clip_sample_range, self.config.clip_sample_range
            )

        if not return_dict:
            return (prev_sample,)

        return FlowSchedulerOutput(prev_sample=prev_sample, pred_original_sample=None)


class CrankNicolsonFlowScheduler(FlowMatchingScheduler):
    """
    Implicit Crank-Nicolson flow scheduler.
    Implements numerical solution of: x_t-1 = x_t + \tau (f(x_t-1, t-1) + f(x_t, t)) / 2
    This is a more stable version of the implicit Euler flow scheduler.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        fp_solver: dict,
        warm_start: bool = True,
        converged_only: bool = False,
        damping: float = 1.0,  # 1.0 = no damping, 0.5 = heavy damping
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model = model
        self.fp_solver = get_solver(fp_solver["name"])
        self.solver_kwargs = fp_solver["args"]
        self.warm_start = warm_start
        self.converged_only = converged_only
        self.damping = damping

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

        self.solver_stats = []
        self.trace = []

        # v_t = self.model(sample, timestep)
        # if not isinstance(v_t, torch.Tensor):
        #     v_t = v_t.sample

        v_t = eval_model(self.model, sample, timestep, None)

        def crank_fp_iter(x):
            x_prev = x.clone()
            # v_tp1 = self.model(x, timestep + self.dt)
            # if not isinstance(v_tp1, torch.Tensor):
            #     v_tp1 = v_tp1.sample

            v_tp1 = eval_model(self.model, x, timestep + self.dt, None)
            x_new = sample + self.dt * (v_t + v_tp1) / 2
            # Apply damping: x = damping * x_new + (1 - damping) * x_prev
            x = self.damping * x_new + (1 - self.damping) * x_prev
            self.trace.append(torch.norm(x - x_prev).item() / x.shape[0])
            return x

        # Warm-start: use explicit Euler step as initial guess
        # CN gets the warm start for free as v_t needs to be computed anyway, so always use it
        if self.warm_start:
            with torch.no_grad():
                x_init = sample + self.dt * v_t
        else:
            x_init = sample.clone()

        prev_sample, _, solver_stats = self.fp_solver(
            crank_fp_iter, x_init, **self.solver_kwargs
        )
        self.solver_stats.append(solver_stats)

        if self.converged_only:
            not_converged = torch.where(
                solver_stats["abs_lowest"] > self.solver_kwargs["tol"]
            )
            prev_sample[not_converged] = x_init[not_converged]
            if len(not_converged[0]) == prev_sample.shape[0]:
                print(f"Warning: Nothing converged, running explicit Euler step.")

        if self.config.clip_sample:
            prev_sample = prev_sample.clamp(
                -self.config.clip_sample_range, self.config.clip_sample_range
            )

        if not return_dict:
            return (prev_sample,)

        return FlowSchedulerOutput(prev_sample=prev_sample, pred_original_sample=None)
