from typing import Union

import torch
from diffusers import DDIMScheduler, DDPMScheduler

from adm.schedulers.scheduling_flow_matching import FlowMatchingScheduler
from adm.inverse_problems.pipelines.pipeline_dps import DPSPipeline
from adm.inverse_problems.pipelines.pipeline_fmps import FMPSPipeline
from adm.inverse_problems.pipelines.pipeline_pgdm import PGDMPipeline
from adm.inverse_problems.pipelines.pipeline_ddrm import DDRMPipeline
from adm.inverse_problems.pipelines.pipeline_red_diff import REDDiffPipeline
from adm.inverse_problems.forward_operators.abstract_forward_operator import (
    ForwardOperator,
)
from adm.inverse_problems.pipelines.pipeline_inverse_problems import (
    InverseProblemPipeline,
)
from adm.inverse_problems.utils.stepsize_schedulers import (
    load_stepsize_scheduler,
)


def get_inverse_problem_solver(
    model: torch.nn.Module,
    scheduler: Union[DDPMScheduler, DDIMScheduler, FlowMatchingScheduler],
    forward_operator: ForwardOperator,
    name: str,
    args: dict,
    **kwargs,
) -> InverseProblemPipeline:
    """
    Get inverse problem solver by name

    Parameters
    ----------
    model : torch.nn.Module
        Model to use for solving inverse problem
    scheduler : Union[DDPMScheduler, DDIMScheduler, FlowMatchingScheduler]
        Scheduler to use for solving inverse problem
    likelihood_step_scheduler : LikelihoodStepSizeScheduler
        Step size scheduler for likelihood term
    kwargs : dict
        Additional parameters for the inverse problem solver

    Returns
    -------
    InverseProblemPipeline
    """

    likelihood_step_scheduler = load_stepsize_scheduler(
        **kwargs["likelihood_step_scheduler"],
        num_inference_steps=kwargs["num_inference_steps"],
    )

    scheduler.set_timesteps(
        num_inference_steps=kwargs["num_inference_steps"],
    )

    if name == "dps":
        return DPSPipeline(
            unet=model,
            scheduler=scheduler,
            likelihood_step_scheduler=likelihood_step_scheduler,
            forward_operator=forward_operator,
            **args,
        )
    elif name == "fmps":
        return FMPSPipeline(
            unet=model,
            scheduler=scheduler,
            likelihood_step_scheduler=likelihood_step_scheduler,
            forward_operator=forward_operator,
            **args,
        )
    elif name == "pgdm":
        return PGDMPipeline(
            unet=model,
            scheduler=scheduler,
            likelihood_step_scheduler=likelihood_step_scheduler,
            forward_operator=forward_operator,
            **args,
        )
    elif name == "ddrm":
        return DDRMPipeline(
            unet=model,
            scheduler=scheduler,
            likelihood_step_scheduler=likelihood_step_scheduler,
            forward_operator=forward_operator,
            **args,
        )
    elif name == "red-diff":
        return REDDiffPipeline(
            unet=model,
            scheduler=scheduler,
            likelihood_step_scheduler=likelihood_step_scheduler,
            forward_operator=forward_operator,
            **args,
        )
    else:
        raise ValueError(f"Unknown inverse problem solver: {name}")
