import os
import copy
import hydra
import torch
import wandb
from omegaconf import DictConfig, OmegaConf
import numpy as np

from adm.utils.data_utils.get_dataset import get_dataset
from adm.utils.utils import print_config
from adm.utils.train_utils.get_lr_scheduler import get_lr_scheduler
from adm.utils.train_utils.get_optimizer import get_optimizer
from adm.utils.wandb import restore_state
from adm.utils.train_utils.trainer import FMPSTrainer as Trainer
from adm.schedulers.load_scheduler import get_scheduler
from adm.models.load_model import get_model
from adm.utils.train_utils.run_utils import (
    make_deterministic,
)
from adm.utils.plot_utils.plots import visualize_images

from adm.inverse_problems.forward_operators.forward_operator_utils import (
    get_forward_operator,
)
from adm.inverse_problems.pipelines.load_pipeline import (
    get_inverse_problem_solver,
)
from adm.inverse_problems.pipelines.pipeline_unconditional import (
    FlowDiffPipeline,
)
from adm.utils.utils import generate_samples, evaluate_fmps, get_save_path
from adm.utils.eval_schedulers import evaluate_schedulers


@hydra.main(version_base=None, config_path="configs/adm", config_name="eval")
def main(config: DictConfig) -> None:
    wandb.init(
        entity=config.wandb.entity,
        project=config.wandb.project,
        id=config.wandb.id,
        mode=config.wandb.mode,
        resume="allow",
    )
    if config.wandb.id is not None:
        print(
            f"Restoring run {config.wandb.id} from wandb with previous config and state."
        )
        loaded_config = OmegaConf.create(dict(wandb.config))
        loaded_config.merge_with(config)
        config = loaded_config

    if hasattr(config, "fp_solver"):
        config.scheduler.fp_solver = config.fp_solver
        del config.fp_solver

    make_deterministic(config.seed)

    train_dataset, data_shape = get_dataset(**config.data, train=True)

    model, vae = get_model(
        input_shape=data_shape,
        **config.model,
    )
    ema_model = copy.deepcopy(model)

    noise_scheduler = get_scheduler(model=model, **config.scheduler)

    optimizer = get_optimizer(config, model)
    lr_scheduler = get_lr_scheduler(config, optimizer)

    if config.wandb.id is None:
        train_start_step = 0
        wandb.config.update(OmegaConf.to_container(config))
        print("Training from scratch.")
    else:
        train_start_step, model, ema_model, optimizer, lr_scheduler = restore_state(
            wandb_project=config.wandb.project,
            wandb_entity=config.wandb.entity,
            wandb_run_id=config.wandb.id,
            restore_step=config.wandb.restore_step,
            model=model,
            ema_model=ema_model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            model_save_dir=config.model_save_dir,
        )
        print(f"Loading model from step {train_start_step}.")

    wandb.watch(model, log="all", log_freq=config.trainer.log_grad_freq)

    print_config(config)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model has {num_params} parameters.")

    if config.train:
        trainer = Trainer(
            config=config,
            model=model,
            ema_model=ema_model,
            vae=vae,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            train_start_step=train_start_step,
            train_dataset=train_dataset,
            noise_scheduler=noise_scheduler,
            timesteps_mode=config.trainer.get("timesteps_mode", "uniform"),
        )
        print("Starting training...")
        print(f"Saving run at: {wandb.run.dir}")
        print(
            f"Saving model to: {get_save_path(config) if config.model_save_dir else 'wandb'}"
        )
        trainer.train()
        print("Training completed.")

    if hasattr(config, "task") and config.task:
        if config.scheduler.name in ["eulerflow-implicit", "crank-nicolson"]:
            raise NotImplementedError(
                "Inverse problem solvers are not compatible with implicit schedulers yet."
            )

        print("Starting evaluation...")

        # 1. Get test data and forward operator
        config.data.update({"num_samples": config.task.num_test_images})
        test_dataset, data_shape = get_dataset(
            **config.data,
            train=False,
        )
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=config.solver.batch_size,
            shuffle=False,
        )

        forward_operator = get_forward_operator(
            **config.task.forward_operator,
            input_shape=data_shape,
            device=model.device,
        )

        # 2. Load solver as diffusers pipeline
        solver = get_inverse_problem_solver(
            model,
            noise_scheduler,
            forward_operator=forward_operator,
            **config.solver,
        )
        solver = solver.to(model.device)

        # Evaluation loop
        for batch in test_loader:
            batch = batch["image"].to(model.device)
            corrupted_batch = forward_operator(batch)
            # Add noise to measurements
            corrupted_batch += config.task.measurement_noise_std * torch.randn_like(
                corrupted_batch
            )
            reconstructions = solver(
                corrupted_batch,
                num_inference_steps=config.solver.num_inference_steps,
            ).images

        # 5. Plot results for last batch
        fig = visualize_images(
            groundtruth=batch,
            corrupted=corrupted_batch,
            reconstructions=reconstructions,
            forward_operator=forward_operator,
        )
        wandb.log({f"eval/{config.task.forward_operator.name}": wandb.Image(fig)})

        print("Evaluation completed.")

    if config.eval_unconditional:
        # Evaluations of the unconditional model
        print("Starting unconditional evaluation...")

        # evaluate_schedulers(
        #     config=config,
        #     model=ema_model,
        #     vae=vae,
        #     scheduler_configs=[dict(config.scheduler)],
        #     num_inference_steps=[200],
        #     names=["heun"],  # , "implicit"],
        #     num_batches=1,  # 5,  # Pass None to use full test set
        #     max_iters=None,
        #     num_lipschitz_batches=0,)

        if hasattr(config, "eval_full") and config.eval_full:
            num_inference_steps = [
                2,
                4,
                8,
                16,
                32,
                64,
            ]
            max_iters = [5, 10, 50, 100]
            num_batches = None  # Use full test set

            evaluate_schedulers(
                config=config,
                model=ema_model,
                vae=vae,
                scheduler_configs=[dict(config.scheduler)],
                num_inference_steps=[200],
                names=["explicit"],  # , "implicit"],
                num_batches=2,  # num_batches,  # 5,  # Pass None to use full test set
                max_iters=None,
                num_lipschitz_batches=0,
            )
        else:
            num_inference_steps = [
                2,
                4,
                8,
            ]
            max_iters = [100]  # [5, 10, 50, 100] # [5, 10, 50, 100, 150]
            num_batches = 1

        # Build scheduler configs (not initialized schedulers)
        scheduler_configs = []

        # Explicit scheduler config
        explicit_config = copy.deepcopy(dict(config.scheduler))
        explicit_config.update(
            {
                "name": "eulerflow",
                "num_inference_steps": 1000,  # not used
                "clip_sample": False,
            }
        )
        scheduler_configs.append(explicit_config)

        heun_config = copy.deepcopy(dict(config.scheduler))
        heun_config.update(
            {
                "name": "heunflow",
                "num_inference_steps": 1000,  # not used
                "clip_sample": False,
            }
        )
        scheduler_configs.append(heun_config)

        # Implicit scheduler config
        implicit_config = copy.deepcopy(dict(config.scheduler))
        implicit_config.update(
            {
                "name": "eulerflow-implicit",
                "future_time": True,
                "warm_start": True,
                "damping": 1.0,
                "converged_only": False,
                "fp_solver": {
                    "name": "broyden",
                    "args": {
                        "max_iter": 150,  # Will be overridden by max_iters sweep
                        "tol": 5e-4,
                        "stop_mode": "abs",
                        "indexing": None,
                        "LBFGS_thres": None,
                        "ls": False,
                        "return_final": True,
                    },
                },
            }
        )
        scheduler_configs.append(implicit_config)

        # Implicit scheduler config
        implicit_config = copy.deepcopy(dict(config.scheduler))
        implicit_config.update(
            {
                "name": "eulerflow-implicit",
                "future_time": True,
                "warm_start": False,
                "damping": 1.0,
                "converged_only": False,
                "fp_solver": {
                    "name": "broyden",
                    "args": {
                        "max_iter": 150,  # Will be overridden by max_iters sweep
                        "tol": 5e-4,
                        "stop_mode": "abs",
                        "indexing": None,
                        "LBFGS_thres": None,
                        "ls": False,
                        "return_final": True,
                    },
                },
            }
        )
        scheduler_configs.append(implicit_config)

        # Crank-Nicolson scheduler config
        crank_config = copy.deepcopy(dict(config.scheduler))
        crank_config.update(
            {
                "name": "crank-nicolson",
                "converged_only": False,
                "damping": 1.0,
                "fp_solver": {
                    "name": "broyden",
                    "args": {
                        "max_iter": 150,  # Will be overridden by max_iters sweep
                        "tol": 5e-4,
                        "stop_mode": "abs",
                        # "indexing": None,
                        # "LBFGS_thres": None,
                        # "ls": False,
                        # "return_final": False,
                    },
                },
            }
        )
        scheduler_configs.append(crank_config)

        evaluate_schedulers(
            config=config,
            model=ema_model,
            vae=vae,
            scheduler_configs=scheduler_configs,
            num_inference_steps=num_inference_steps,
            names=[
                "explicit",
                "heun",
                "implicit",
                "implicit_cold",
                "crank",
            ],  # , "implicit"],
            num_batches=num_batches,  # 5,  # Pass None to use full test set
            max_iters=max_iters,
            num_lipschitz_batches=0,
        )
        # model_pipeline = FlowDiffPipeline(
        #     unet=model,
        #     scheduler=noise_scheduler,
        # ).to(model.device)

        # evaluate_fmps(
        #     config,
        #     model_pipeline,
        #     wandb_chart_name=f"eval/{scheduler_config['name']}/unconditional model",
        #     is_image=len(data_shape) == 3,
        # )


if __name__ == "__main__":
    main()
