import torch
from diffusers import SchedulerMixin
from adm.schedulers.scheduling_diffusers import DDIM, DDPM
from adm.schedulers.scheduling_ddim_aoc import (
    PartiallyMergedDDIMScheduler,
    MergedDDIMScheduler,
)
from adm.schedulers.scheduling_flow_matching import (
    EulerFlowScheduler,
    HeunFlowScheduler,
)
from adm.schedulers.scheduling_implicit_flows import (
    ImplicitEulerFlowScheduler,
    CrankNicolsonFlowScheduler,
)
from adm.schedulers.scheduling_flows_aoc import (
    MergedEulerFlowScheduler,
    PartiallyMergedEulerFlowScheduler,
    ImplicitEulerFlowSchedulerAOC,
    ImplicitMergedEulerFlowSchedulerAOC,
)


def get_scheduler(
    name: str, model: torch.nn.Module, num_inference_steps: int, **kwargs
) -> SchedulerMixin:
    """
    Load scheduler with specified kwargs and sets num_inference steps.
    This is required even for training for all AOC schedulers due to the absorbed beta.
    """
    if name == "ddim":
        # Standard DDIM scheduler
        # Implements: x_t-1 = alpha x_t + beta f(x_t, t)
        noise_scheduler = DDIM(**kwargs)
    elif name == "ddpm":
        # Standard DDPM scheduler
        # Implements: x_t-1 = alpha x_t + beta f(x_t, t) + noise
        noise_scheduler = DDPM(**kwargs)
    elif name == "eulerflow":
        # Euler flow scheduler
        # Implements: x_t-1 = x_t + f(x_t, t) dt
        noise_scheduler = EulerFlowScheduler(**kwargs)
    elif name == "heunflow":
        # Heun flow scheduler
        # Implements: x_t-1 = x_t + 0.5 * (f(x_t, t) + f(x_t-1, t-1)) dt
        noise_scheduler = HeunFlowScheduler(**kwargs)
    elif name == "eulerflow-implicit":
        # Implicit euler flow scheduler
        # Implements: x_t-1 = x_t + f(x_t-1, t) dt
        noise_scheduler = ImplicitEulerFlowScheduler(model=model, **kwargs)
    elif name == "crank-nicolson":
        # Crank-Nicolson scheduler
        # Implements: x_t-1 = x_t + 0.5 * (f(x_t, t) + f(x_t-1, t-1)) dt
        noise_scheduler = CrankNicolsonFlowScheduler(model=model, **kwargs)

    ##### AOC SPECIFIC SCHEDULERS #####
    elif "ddim-beta-merged" in name:
        # Merges DDIM scheduler coefficient beta into model prediction.
        # Implements: x_t-1 = alpha x_t + f(x_t, t)
        noise_scheduler = PartiallyMergedDDIMScheduler(**kwargs)
    elif name == "ddim-merged":
        # Merges whole DDIM scheduler into model prediction.
        # Implements: x_t-1 = f(x_t, t)
        noise_scheduler = MergedDDIMScheduler(**kwargs)
    elif name == "eulerflow-beta-merged":
        # Euler flow scheduler with absorbed stepsize dt (=beta)
        # Implements: x_t-1 = x_t + f(x_t, t)
        noise_scheduler = PartiallyMergedEulerFlowScheduler(**kwargs)
    elif name == "eulerflow-merged":
        # Euler flow scheduler with absorbed beta
        # Implements: x_t-1 = f(x_t, t)
        noise_scheduler = MergedEulerFlowScheduler(**kwargs)
    elif name == "eulerflow-implicit-aoc":
        # Euler flow scheduler with implicit Euler step
        # Implements: x_t-1 = x_t + f(x_t-1, t) dt
        noise_scheduler = ImplicitEulerFlowSchedulerAOC(model=model, **kwargs)
    elif name == "eulerflow-merged-implicit":
        # Euler flow scheduler with implicit Euler step and absorbed beta
        # Implements: x_t-1 = f(x_t-1, t)
        noise_scheduler = ImplicitMergedEulerFlowSchedulerAOC(model=model, **kwargs)
    else:
        raise NotImplementedError(f"Scheduler {name} not implemented.")

    # Always set timesteps as they are fixed between training and sampling for all absorbed schedulers
    noise_scheduler.set_timesteps(num_inference_steps)
    return noise_scheduler
