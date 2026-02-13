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
from adm.utils.train_utils.trainer import AOCTrainer as Trainer
from adm.schedulers.load_scheduler import get_scheduler
from adm.models.load_model import get_model
from adm.utils.train_utils.run_utils import (
    make_deterministic,
)
from adm.utils.plot_utils.plots import plot_weight_histogram
from adm.models.aoc.digital_twin.aoc_instance import (
    export_aoc_flow_instances_lean,
    sample_aoc_flow_instances,
)

from adm.utils.eval import (
    eval_err_per_iter_from_json,
    eval_err_per_fp_from_json,
    load_and_eval_model_from_json,
)
from adm.utils.aoc_utils.model_postprocessing import (
    get_relaxed_fp_model,
    get_normalized_model,
    update_nsteps,
    get_quantized_model,
)
from adm.utils.aoc_utils.aoc_diffusion_utils import (
    test_calculation_of_new_deq_injection,
    check_new_export,
)


@hydra.main(version_base=None, config_path="configs/adm_aoc", config_name="eval")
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
        loaded_config = dict(wandb.config)
        if not loaded_config:
            raise ValueError("Wandb run not found, check the id and project.")
        loaded_config.update(OmegaConf.to_container(config))
        config = OmegaConf.create(loaded_config)
        if config.model.unit_cell.matrix_structure.layer_order == "best":
            config.model.unit_cell.matrix_structure.layer_order = wandb.summary[
                "slm_layout"
            ]

    make_deterministic(config.seed)

    # Make config hierarchical again
    if hasattr(config, "unit_cell"):
        config.model.unit_cell = config.unit_cell
        del config.unit_cell
    if hasattr(config, "matrix_structure"):
        config.model.unit_cell.matrix_structure = config.matrix_structure
        del config.matrix_structure

    train_dataset, data_shape = get_dataset(
        **config.data,
        train=True,
        plot=True,
    )

    model, vae = get_model(
        **config.model,
        input_shape=data_shape,
        num_train_timesteps=config.scheduler.num_train_timesteps,
        num_inference_steps=config.scheduler.num_inference_steps,
    )
    ema_model = copy.deepcopy(model)
    ema_model.eval()

    noise_scheduler = get_scheduler(model=model, **config.scheduler)

    optimizer = get_optimizer(config, model)
    lr_scheduler = get_lr_scheduler(config, optimizer)

    if config.wandb.id is None:
        train_start_step = 0
        config.wandb.id = wandb.run.id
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
        )
        print("Starting the training...")
        print(f"Saving run at: {wandb.run.dir}")
        trainer.train()
        print("Training completed.")

    if config.export:
        # Export specific arguments can be just changed here no need for hydra
        # EXPORT PARAMETERS
        ######################################################################
        n_max_instances = 1000
        euler_selfiters = 250
        num_inference_steps = None
        eval_quantized = True
        apply_output_saturation = True
        compensate_weight_distortion = (
            False  # not model.unit_cell_._apply_weight_distortion
        )

        channelwise = "alpha"  # "alpha" or "beta" or False
        beta_min = 5.0
        beta_max = 28.0
        alpha_min = 0.4
        ######################################################################

        # Overwrite model and noise_scheduler with the export parameters
        model = update_nsteps(model, num_inference_steps=num_inference_steps)
        model, alpha, beta = get_normalized_model(
            model,
            channelwise=channelwise,
            beta_min=beta_min,
            beta_max=beta_max,
            alpha_min=alpha_min,
            undo_weight_distortion=compensate_weight_distortion,
        )
        model, alpha = get_relaxed_fp_model(model=model, alpha=alpha)
        if eval_quantized:
            model = get_quantized_model(model)
        model._apply_output_saturation = apply_output_saturation

        # noise_scheduler holds an independent copy of model so need to update
        noise_scheduler.model = model
        print(
            f"Changing Euler selfiters from {noise_scheduler.euler_selfiters} to {euler_selfiters}."
        )
        noise_scheduler.euler_selfiters = euler_selfiters

        wandb_section = "export"
        wandb_section += "_quantized" if eval_quantized else ""
        wandb_section += f"_channelwise_{channelwise}" if channelwise else ""

        # Create export location
        assert config.wandb.id is not None and config.wandb.restore_step is not None
        name = (
            "export_run-id_"
            + config.wandb.id
            + "_step_"
            + str(config.wandb.restore_step)
        )
        if channelwise == "alpha":
            name += "_channelwise_alpha"
        elif channelwise == "beta":
            name += f"_alpha={alpha.mean():.2f}_channelwise_beta"
        else:
            name += f"_alpha={alpha.mean():.2f}"
        export_folder = os.path.join("export/", name)
        os.makedirs(export_folder, exist_ok=True)
        print(f"Exporting to {export_folder}.")

        # Run the sampling pipeline to save intermediate states
        samples, samples_dict, exp_tensors = sample_aoc_flow_instances(
            model=model,
            noise_scheduler=noise_scheduler,
            n_max_instances=n_max_instances,
            seed=config.seed,
            wandb_section=wandb_section,
        )

        # In the future we should only do the following line:
        export_aoc_flow_instances_lean(
            model,
            bitwidth=9,
            exp_tensors=exp_tensors,
            n_max_instances=n_max_instances,
            export_folder=export_folder,
            train_dataset=train_dataset,
        )

        print("Export completed.")

        print("Testing exported model.")
        if config.scheduler.num_inference_steps > 1:
            print("Testing computation of new DEQ injection from previous output.")
            test_calculation_of_new_deq_injection(export_folder, step=1)

        print("Evaluating exported model.")
        load_and_eval_model_from_json(
            export_folder=export_folder,
            model=model,
            n_max_instances=n_max_instances,
            repeats=1,
            average_iters=1,
            iter_err_std=0,  # model.config.analog_noise_std,
        )

        print("Evaluation of exported model completed.")
        print("Tests complete.")
        print(f"Export data and plots: {export_folder}")


if __name__ == "__main__":
    main()
