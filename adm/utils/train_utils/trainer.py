import os
import wandb
import matplotlib.pyplot as plt
from typing import Union, Any, Optional
from tqdm import tqdm
import copy
import numpy as np
from collections.abc import Iterable
import time
from abc import abstractmethod, ABC

import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from diffusers.schedulers import SchedulerMixin
from accelerate import Accelerator

import torchdeq


from adm.pipelines.pipeline_aocflow import AOCFlowPipeline as Pipeline
from adm.inverse_problems.pipelines.pipeline_unconditional import (
    FlowDiffPipeline,
)

from adm.utils.plot_utils.plots import plot_samples, plot_image_grid
from adm.utils.utils import (
    vec_to_img,
    generate_samples,
    evaluate_fmps,
    get_save_path,
)
from adm.utils.eval import (
    plot_activations_histogram,
    plot_deq_injection,
    plot_aoc_matrix,
    plot_tanh_count,
    plot_fp_convergence,
    compute_num_iters,
)

from adm.schedulers.scheduling_flow_matching import FlowMatchingScheduler
from adm.schedulers.scheduling_flows_aoc import (
    ImplicitEulerFlowSchedulerAOC,
)
from adm.utils.plot_utils.convergence_trace import (
    plot_solver_traces,
    plot_solver_traces_per_sample,
)

from adm.utils.plot_utils.plots import plot_2d_samples
from adm.models.eval_model import eval_model
from adm.utils.train_utils.losses import activation_regularization
from adm.utils.metrics import compute_sample_metrics


class BaseTrainer(ABC):

    def __init__(
        self,
        config: DictConfig,
        train_dataset: torch.utils.data.Dataset[Any],
        model: torch.nn.Module,
        vae: Optional[torch.nn.Module],
        noise_scheduler: SchedulerMixin,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
        ema_model: Optional[torch.nn.Module] = None,
        train_start_step: int = 0,
        timesteps_mode="uniform",
    ):
        self.config = config
        self.model = model
        self.train_dataset = train_dataset
        self.noise_scheduler = noise_scheduler
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.ema_model = ema_model
        self.vae = vae
        self.train_start_step = train_start_step
        self.timesteps_mode = timesteps_mode

        self.train_dataloader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.config.trainer.train_batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=self.config.trainer.num_workers,
            pin_memory=False,
            # persistent_workers=True,
            # prefetch_factor=10,  # Add this - prefetch 2 batches per worker
        )
        self.is_image = type(self.train_dataset[0]) == dict and (
            "image" in self.train_dataset[0].keys()
            or "latent" in self.train_dataset[0].keys()
        )

        save_dir = (
            self.config.model_save_dir if self.config.model_save_dir else wandb.run.dir
        )
        self.accelerator = Accelerator(
            mixed_precision=self.config.trainer.mixed_precision,
            gradient_accumulation_steps=self.config.trainer.gradient_accumulation_steps,
            log_with="tensorboard",
            cpu=False,
            project_dir=os.path.join(save_dir, "logs"),
        )

    def update_ema(self, accelerator, global_step: int):
        """Update EMA model parameters"""
        if self.ema_model is None:
            return

        decay = min(
            self.config.trainer.ema_decay, (1 + global_step) / (10 + global_step)
        )

        with torch.no_grad():
            for ema_param, param in zip(
                accelerator.unwrap_model(self.ema_model).parameters(),
                accelerator.unwrap_model(self.model).parameters(),
            ):
                ema_param.data = decay * ema_param.data + (1 - decay) * param.data

    def train(self):
        if self.accelerator.is_main_process:
            if self.config.model_save_dir is not None:
                os.makedirs(self.config.model_save_dir, exist_ok=True)
            self.accelerator.init_trackers("train_example")

        (
            self.model,
            self.ema_model,
            self.optimizer,
            self.train_dataloader,
            self.lr_scheduler,
            self.noise_scheduler,
            self.vae,
        ) = self.accelerator.prepare(
            self.model,
            self.ema_model,
            self.optimizer,
            self.train_dataloader,
            self.lr_scheduler,
            self.noise_scheduler,
            self.vae,
        )

        # NOTE: EMA model is already prepared above, don't prepare again!

        global_step = self.train_start_step
        epoch = 0
        training_complete = False

        # Set inference timesteps as AOC models depend on them due to absorbed beta
        self.noise_scheduler.set_timesteps(self.config.scheduler.num_inference_steps)

        self.model.train()
        if hasattr(self.model, "vae"):
            for param in self.model.vae.parameters():
                param.requires_grad = False

        progress_bar = tqdm(
            total=self.config.trainer.total_train_steps,
            disable=not self.accelerator.is_local_main_process,
        )

        # Initialize timing accumulators
        timing_stats = {
            "data_loading": 0.0,
            "data_preprocessing": 0.0,
            "vae_encoding": 0.0,
            "forward_pass": 0.0,
            "loss_computation": 0.0,
            "backward_pass": 0.0,
            "optimization": 0.0,
            "ema_update": 0.0,
            "metrics_computation": 0.0,
            "sampling": 0.0,
            "model_saving": 0.0,
            "total_step": 0.0,
        }
        step_count = 0

        while True:
            epoch_start = time.perf_counter()
            step_end = epoch_start
            for i, clean_samples in enumerate(self.train_dataloader):
                # Dataloader timing - measure time to load the batch
                dataloader_end = time.perf_counter()
                dataloader_time = dataloader_end - step_end

                step_start = time.perf_counter()

                # Data preprocessing timing
                preprocess_start = time.perf_counter()
                if isinstance(clean_samples, dict) and "image" in clean_samples:
                    clean_samples = clean_samples["image"]

                vae_time = 0.0
                if type(self.model).__name__ == "LatentDigitalTwinWeightTied":
                    vae_start = time.perf_counter()
                    clean_samples = self.model.vae.encode(
                        clean_samples
                    ).loc  # do not sample, just take mean st deterministic during training
                    vae_time = time.perf_counter() - vae_start

                elif self.vae is not None:
                    if isinstance(clean_samples, dict) and "latent" in clean_samples:
                        # Using previously encoded latent dataset
                        clean_samples = clean_samples[
                            "latent"
                        ]  # FIXME: DEBUGGING * self.config.model.latent_scaling
                    else:
                        vae_start = time.perf_counter()
                        with torch.no_grad():
                            clean_samples = (
                                self.vae.encode(clean_samples).latent_dist.sample()
                                * self.config.model.latent_scaling
                            )
                        vae_time = time.perf_counter() - vae_start

                # Sample noise to add to the samples
                noise = torch.randn(clean_samples.shape).to(clean_samples.device)
                bs = clean_samples.shape[0]

                # Sample timesteps, `timestep_scaled` is always in [0, 1]
                timesteps, timesteps_scaled = self.sample_timesteps(
                    bs, clean_samples.device
                )

                # Add noise to clean samples according to timestep and get prediction target
                # (noise for diffusion; vector field for FM)
                # wraps the `add_noise` method of diffusers schedulers
                noisy_samples, prediction_target = (
                    self.noise_scheduler.add_noise_and_get_target(
                        clean_samples, noise, timesteps
                    )
                )

                preprocess_time = time.perf_counter() - preprocess_start

                with self.accelerator.accumulate(self.model):

                    # Enable gradients for Jacobian regularization if needed
                    if self.config.trainer.jac_reg > 0.0 and not hasattr(
                        self.model, "reg_loss"
                    ):
                        noisy_samples = noisy_samples.requires_grad_(True)

                    forward_start = time.perf_counter()
                    model_pred = self.eval_model(
                        noisy_samples, timesteps, timesteps_scaled
                    )
                    forward_time = time.perf_counter() - forward_start
                    loss_start = time.perf_counter()

                    loss = F.mse_loss(
                        model_pred,
                        prediction_target,
                    )

                    reg_loss = torch.tensor(0.0, device=loss.device)
                    # REGULARIZATIONS
                    if self.config.trainer.jac_reg > 0.0:
                        # Force the largest eigenvalue to be small (improved FP convergence)
                        if hasattr(self.model, "reg_loss"):
                            loss += self.config.trainer.jac_reg * self.model.reg_loss
                        else:
                            jac_reg = torchdeq.loss.jac_reg(
                                model_pred, noisy_samples, create_graph=False
                            )
                            reg_loss += self.config.trainer.jac_reg * jac_reg

                    if (
                        hasattr(self.config.trainer, "spectral_reg")
                        and self.config.trainer.spectral_reg > 0.0
                    ):
                        # Spectral regularization: penalize large spectral norms of weight matrices
                        spectral_loss = self._compute_spectral_reg()
                        reg_loss += self.config.trainer.spectral_reg * spectral_loss

                    if (
                        hasattr(self.config.trainer, "activation_reg")
                        and self.config.trainer.activation_reg > 0.0
                    ):
                        # Force the activations to be small
                        reg_loss += (
                            self.config.trainer.activation_reg
                            * activation_regularization(
                                fp_trajectory=self.model.solver_stats["trajectory"],
                                max_value=self.config.trainer.activation_max_value,
                            )
                        )

                    if (
                        hasattr(self.config.trainer, "deq_inj_reg")
                        and self.config.trainer.deq_inj_reg > 0.0
                    ):
                        # Force DEQ injection to be large (needed for experiment)
                        deq_inj = self.model.solver_stats["deq_inj_total"].abs()
                        # Linear incentive for large bias
                        threshold = self.config.trainer.deq_inj_threshold
                        reg_small = (
                            torch.where(deq_inj < threshold, deq_inj, 0.0)
                            .norm(dim=-1)
                            .mean()
                        )
                        # Infinite penalty for too large bias
                        reg_large = (
                            1e6
                            * torch.norm(
                                torch.where(deq_inj > 1.0, (deq_inj - 1.0) ** 2.0, 0.0),
                                dim=-1,
                            ).mean()
                        )
                        reg_loss += self.config.trainer.deq_inj_reg * (
                            reg_large - reg_small
                        )

                    # Add all regularization losses
                    loss += reg_loss

                    loss_time = time.perf_counter() - loss_start

                    # Backward pass timing
                    backward_start = time.perf_counter()

                    self.accelerator.backward(loss)
                    backward_time = time.perf_counter() - backward_start

                    # Optimization timing
                    optim_start = time.perf_counter()
                    if global_step % 100 == 0:
                        grad_norm = compute_gradient_norm(self.model.parameters())
                    self.accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()
                    optim_time = time.perf_counter() - optim_start

                    # EMA update timing
                    ema_start = time.perf_counter()
                    self.update_ema(self.accelerator, global_step)
                    ema_time = time.perf_counter() - ema_start

                # Update timing statistics
                timing_stats["data_loading"] += dataloader_time
                timing_stats["data_preprocessing"] += preprocess_time
                timing_stats["vae_encoding"] += vae_time
                timing_stats["forward_pass"] += forward_time
                timing_stats["loss_computation"] += loss_time
                timing_stats["backward_pass"] += backward_time
                timing_stats["optimization"] += optim_time
                timing_stats["ema_update"] += ema_time
                step_count += 1

                logs = {
                    "loss": loss.detach().item(),
                    "reg_loss": reg_loss.detach().item(),
                    "lr": self.lr_scheduler.get_last_lr()[0],
                    "step": global_step,
                }

                # Log to wandb every 100 steps (was every step - major slowdown)
                if global_step % 100 == 0:
                    # Log timing information
                    avg_timings = {
                        f"timing/{k}": v / step_count
                        for k, v in timing_stats.items()
                        if v > 0
                    }
                    logs.update(avg_timings)
                    # Log per-step timing
                    step_time = time.perf_counter() - step_start
                    logs["timing/step_total"] = step_time
                    logs["timing/dataloader_current"] = dataloader_time
                    logs["grad_norm"] = grad_norm

                    wandb.log(logs)
                    progress_bar.set_postfix(**logs)

                if self.accelerator.is_main_process:
                    is_last_step = (
                        global_step == self.config.trainer.total_train_steps - 1
                    )
                    is_sampling_step = (
                        global_step % self.config.trainer.sample_image_freq == 0
                    )
                    is_save_step = self.config.trainer.save_model_freq > 0 and (
                        (global_step + 1) % self.config.trainer.save_model_freq == 0
                    )
                    is_metrics_step = self.config.trainer.log_metrics_freq > 0 and (
                        (global_step + 1) % self.config.trainer.log_metrics_freq == 0
                    )

                    if is_metrics_step or is_last_step:
                        metrics_start = time.perf_counter()
                        logs = self.compute_metrics(
                            logs=logs,
                            epoch=epoch,
                            global_step=global_step,
                            accelerator=self.accelerator,
                        )
                        metrics_time = time.perf_counter() - metrics_start
                        timing_stats["metrics_computation"] += metrics_time
                        wandb.log(logs)

                    if is_sampling_step or is_last_step:
                        sampling_start = time.perf_counter()
                        self.sample_images(
                            self.accelerator, plot_overiters=is_last_step
                        )
                        sampling_time = time.perf_counter() - sampling_start
                        timing_stats["sampling"] += sampling_time

                    if is_save_step or is_last_step:
                        save_start = time.perf_counter()
                        self.save_model(global_step)
                        save_time = time.perf_counter() - save_start
                        timing_stats["model_saving"] += save_time

                step_end = time.perf_counter()
                total_step_time = step_end - step_start
                timing_stats["total_step"] += total_step_time

                global_step += 1
                progress_bar.update(1)
                # terminate training condition
                if global_step >= self.config.trainer.total_train_steps:
                    training_complete = True
                    break  # break for loop (epoch)
            epoch += 1
            if training_complete:
                break  # break while loop (training)

    def sample_timesteps(self, batchsize, device):
        """
        Samples a batch of timesteps. Depending on the model we need timesteps in float([0, 1]) or int([0, T-1]).
        Returns the timesteps and their scaled counterpart as floats in [0, 1].

        Args:
            batchsize: Number of timesteps to sample
            device: Device to put the timesteps on
        Returns:
            timesteps: Tensor of shape (batchsize,) with the sampled timesteps in int([0,T-1])
            timesteps_scaled: Tensor of shape (batchsize,) in float([0, 1])

        """
        if isinstance(self.noise_scheduler, FlowMatchingScheduler):
            # FIXME: For UNet2DModel timesteps might have to be ints on a large scale but it's not clear from the docs.
            # For flow matching timesteps are floats in [0, 1] and the prediction target is the vector field
            if self.timesteps_mode == "uniform":
                timesteps = torch.rand((batchsize,), device=device).float()
            elif self.timesteps_mode == "logit_normal":
                # Logit-normal distribution (SD3-style)
                # mean > 0 biases toward t=1 (clean images), helping with fine details
                # mean=0, std=1 centers at t=0.5
                mean = 1.0  # Can increase to 0.5-1.0 to focus more on refinement
                std = 1.0
                timesteps = (
                    torch.randn((batchsize,), device=device).float() * std + mean
                )
                timesteps = torch.sigmoid(timesteps)  # map to [0, 1]
            elif self.timesteps_mode == "logistic_gaussian":
                # Legacy name, same as logit_normal with mean=0, std=1
                timesteps = torch.randn((batchsize,), device=device).float()
                timesteps = torch.sigmoid(timesteps)  # map to [0, 1]
            else:
                raise NotImplementedError(
                    f"Timesteps mode {self.timesteps_mode} not implemented."
                )
            timesteps_scaled = timesteps
        else:
            # Sample a random timestep for each sample as int in [0, T-1]
            timesteps = torch.randint(
                0,
                self.noise_scheduler.config.num_train_timesteps,
                (batchsize,),
                device=device,
            ).long()

            # Scale time to be in [0, 1]
            timesteps_scaled = (
                timesteps.float() / self.config.scheduler.num_train_timesteps
            )

        return timesteps, timesteps_scaled

    def save_model(self, global_step: int):
        """
        Saves model to save_path. The save_path is set to the wandb run directory if no save_path is given,
        in this case it is uploaded to wandb automatically.
        """
        if self.config.model_save_dir:
            # If we don't want to upload model to wandb (e.g. huge models),
            save_path = get_save_path(self.config)
        else:
            save_path = wandb.run.dir
        model_state_path = os.path.join(save_path, "model", f"step_{global_step}.pt")
        os.makedirs(os.path.split(model_state_path)[0], exist_ok=True)
        print(f"Saving model checkpoint at step {global_step} in {model_state_path}.")
        torch.save(
            {
                "model": self.model.state_dict(),
                "ema_model": self.ema_model.state_dict(),
                "lr_scheduler": self.lr_scheduler.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "step": global_step,
                "config": self.config,
            },
            model_state_path,
        )
        # This makes sure that the model is saved already during the run and not only in the end
        if self.config.model_save_dir is None:
            wandb.save(model_state_path, base_path=save_path)

    def _compute_spectral_reg(self, target_spectral_norm=1.0):
        """
        Compute spectral regularization loss.
        Penalizes weight matrices whose spectral norm exceeds target_spectral_norm.

        Args:
            target_spectral_norm: Target maximum spectral norm (default: 1.0 for contractive maps)

        Returns:
            Scalar regularization loss
        """
        spectral_loss = torch.tensor(0.0, device=next(self.model.parameters()).device)
        num_matrices = 0

        for name, param in self.model.named_parameters():
            if "weight" in name and param.dim() >= 2:
                # Reshape to 2D for spectral norm computation
                weight_2d = param.view(param.size(0), -1)

                # Power iteration for spectral norm (1 iteration for efficiency)
                with torch.no_grad():
                    u = torch.randn(weight_2d.size(0), 1, device=param.device)
                    u = u / torch.norm(u)

                v = torch.mm(weight_2d.t(), u)
                v = v / (torch.norm(v) + 1e-8)
                u_new = torch.mm(weight_2d, v)
                spectral_norm = torch.norm(u_new)

                # Penalize if spectral norm exceeds target
                if spectral_norm > target_spectral_norm:
                    spectral_loss += (spectral_norm - target_spectral_norm) ** 2
                num_matrices += 1

        if num_matrices > 0:
            spectral_loss = spectral_loss / num_matrices

        return spectral_loss

    @abstractmethod
    def eval_model(self, noisy_samples, timesteps, timesteps_scaled):
        """
        Evaluates the model on the given noisy samples and timesteps.
        This method should be overridden by subclasses.

        Args:
            noisy_samples: Noisy samples to evaluate the model on
            timesteps: Timesteps corresponding to the noisy samples
            timesteps_scaled: Scaled timesteps in [0, 1]

        Returns:
            model_pred: Model predictions
        """
        pass

    @abstractmethod
    def sample_images(self, accelerator: Accelerator, plot_overiters: bool = False):
        """
        Samples images from the model and logs them to wandb.

        Args:
            accelerator: Accelerator object for distributed training
            plot_overiters: Whether to plot overiterations
        """
        pass

    @abstractmethod
    def compute_metrics(
        self,
        logs: dict,
        epoch: int,
        global_step: int,
        accelerator: Accelerator,
    ) -> dict:
        """
        Computes metrics on the validation set and logs them to wandb.

        Args:
            logs: Dictionary to store the logs
            epoch: Current epoch
            global_step: Current global step
            accelerator: Accelerator object for distributed training
        Returns:
            logs: Updated logs dictionary with computed metrics
        """
        pass


class AOCTrainer(BaseTrainer):
    """
    Trainer for AOC models. It inherits from BaseTrainer and implements the evaluation functions for AOC models.
    """

    def eval_model(self, noisy_samples, timesteps, timesteps_scaled):
        if isinstance(self.noise_scheduler, ImplicitEulerFlowSchedulerAOC):
            # This scheduler just learns the VF the conditioning is only used at inference time
            conditioning = torch.tensor(0)
        else:
            conditioning = noisy_samples

        model_pred = self.model(
            noisy_samples, timesteps_scaled, conditioning=conditioning
        )
        return model_pred

    def sample_images(self, accelerator, plot_overiters=False):
        logs = {}

        # LatentDigitalTwinWeightTied does not
        # if not isinstance(self.model, LatentDigitalTwinWeightTied):
        self.model.eval()
        pipeline_standard = Pipeline(
            unet=accelerator.unwrap_model(self.model),
            scheduler=self.noise_scheduler,
        ).to(accelerator.device)

        if self.ema_model is not None:
            # if not isinstance(self.model, LatentDigitalTwinWeightTied):
            self.ema_model.eval()  # probably superfluous
            pipeline_ema = Pipeline(
                unet=accelerator.unwrap_model(self.ema_model),
                scheduler=self.noise_scheduler,
            ).to(accelerator.device)

        for i, pipeline in enumerate([pipeline_standard, pipeline_ema]):
            pipeline_str = "standard" if i == 0 else "ema"

            pipeline_output = pipeline(
                batch_size=100 if self.is_image else 10000,
                generator=torch.manual_seed(self.config.seed),
            )
            fig = plot_samples(pipeline_output.images)

            abs_trace, logs = plot_fp_convergence(
                pipeline.logs["abs_trace"],
                logs,
                self_iters=self.model.config.self_iters,
            )

            # Add a textbox outside the plot
            props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)
            fig.text(
                0.30,
                0.92,
                compute_num_iters(
                    abs_trace, self.model.config.self_iters, explicit=False
                ),
                fontsize=12,
                bbox=props,
                ha="center",
            )
            plt.subplots_adjust(
                bottom=0.2
            )  # Adjust the bottom margin to make space for the textbox
            # plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust the rect parameter to make space for the textbox
            logs[f"samples_{pipeline_str}/default"] = wandb.Image(fig)
            plt.close()

            logs["activations"] = wandb.Image(
                plot_activations_histogram(self.model.solver_stats["trajectory"])
            )
            plt.close()

            logs["deq_injection"] = wandb.Image(
                plot_deq_injection(self.model.solver_stats["deq_inj_total"])
            )
            plt.close()

            logs["weight_matrix"] = wandb.Image(plot_aoc_matrix(self.model.unit_cell_))
            plt.close()

            # just once (not for both pipelines): plot VAE samples (same for all pipelines)
            if i == 0 and "images_vae" in pipeline.logs.keys():
                fig_vae = plot_samples(pipeline.logs["images_vae"])
                logs[f"vae_decoder_only_start_equals_samples_{pipeline_str}"] = (
                    wandb.Image(
                        fig_vae
                    )  # use the same base distribution sample as samples_{pipeline_str}/default
                )
                plt.close(fig_vae)

            if hasattr(self.noise_scheduler, "euler_selfiters"):
                scheduler = copy.deepcopy(self.noise_scheduler)
                scheduler.euler_selfiters = 1
                pipeline_explicit = Pipeline(
                    unet=accelerator.unwrap_model(self.model),
                    scheduler=scheduler,
                ).to(accelerator.device)
                pipeline_output = pipeline_explicit(
                    batch_size=100 if self.is_image else 10000,
                    generator=torch.manual_seed(self.config.seed),
                )
                fig = plot_samples(pipeline_output.images)
                # Add a textbox outside the plot
                props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)
                fig.text(
                    0.30,
                    0.92,
                    compute_num_iters(
                        abs_trace, self.model.config.self_iters, explicit=True
                    ),
                    fontsize=12,
                    bbox=props,
                    ha="center",
                )
                plt.subplots_adjust(bottom=0.2)
                logs[f"samples_{pipeline_str}/explicit"] = wandb.Image(fig)
                plt.close()

                scheduler = copy.deepcopy(self.noise_scheduler)
                scheduler.future_time = True
                pipeline_fixed = Pipeline(
                    unet=accelerator.unwrap_model(self.model),
                    scheduler=scheduler,
                ).to(accelerator.device)
                pipeline_output = pipeline_fixed(
                    batch_size=100 if self.is_image else 10000,
                    generator=torch.manual_seed(self.config.seed),
                )
                fig = plot_samples(pipeline_output.images)
                # Add a textbox outside the plot
                props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)
                fig.text(
                    0.30,
                    0.92,
                    compute_num_iters(
                        abs_trace, self.model.config.self_iters, explicit=False
                    ),
                    fontsize=12,
                    bbox=props,
                    ha="center",
                )
                plt.subplots_adjust(bottom=0.2)
                logs[f"samples_{pipeline_str}/implicit_correct"] = wandb.Image(fig)
                plt.close()
            else:
                # Used for overiter plots
                pipeline_explicit = pipeline

            if plot_overiters:
                num_inf_steps = self.config.scheduler.num_inference_steps
                if isinstance(self.config.trainer.num_overiterations, Iterable):
                    num_overiterations = self.config.trainer.num_overiterations
                else:
                    num_overiterations = [self.config.trainer.num_overiterations]

                for overiters in num_overiterations:
                    pipeline_output = pipeline_explicit(
                        batch_size=100 if self.is_image else 10000,
                        generator=torch.manual_seed(self.config.seed),
                        num_overiterations=overiters,
                    )
                    fig = plot_samples(pipeline_output.images)
                    logs[
                        f"samples_{pipeline_str}/explicit_overiters_{num_inf_steps + overiters}/{num_inf_steps}"
                    ] = wandb.Image(fig)
                    plt.close()

        wandb.log(logs)
        self.model.train()

    def compute_metrics(self, logs, epoch, global_step, **kwargs):
        logs["global_step"] = global_step
        logs["epoch"] = epoch

        if hasattr(self.model, "deq_"):
            # log solver;
            fig, ax = plt.subplots(1, 1, tight_layout=True)
            nstep = self.model.solver_stats["nstep"].detach().cpu().numpy()
            ax.hist(nstep, bins=50)
            logs["f_solver/break_step"] = wandb.Image(fig)
            plt.close()

            fig = plot_solver_traces(
                self.model.solver_stats, start_idx=5, only_converged=True
            )
            logs["f_solver/traces"] = wandb.Image(fig)
            plt.close()

            fig = plot_solver_traces_per_sample(self.model.solver_stats, start_idx=5)
            logs["f_solver/traces_per_sample"] = wandb.Image(fig)
            plt.close()

        # weight matrix properties
        if hasattr(self.model, "unit_cell_"):
            weights = self.model.unit_cell_.matrix
            eigvals = torch.linalg.eigvals(weights)
            logs["weights/eigval_mean_abs"] = torch.mean(torch.abs(eigvals)).item()
            logs["weights/eigval_std_abs"] = torch.std(torch.abs(eigvals)).item()
            logs["weights/eigval_max_abs"] = torch.max(torch.abs(eigvals)).item()
            logs["weights/max_val"] = torch.max(weights).item()
            logs["weights/min_val"] = torch.min(weights).item()
            bias = self.model.unit_cell_.bias
            logs["weights/bias_norm"] = torch.norm(bias).item()

            # Scalings and AOC hyperparams
            logs["scaling/in_scaling"] = self.model.in_scaling.clone().detach()
            logs["scaling/out_scaling"] = self.model.out_scaling.clone().detach()
            logs["scaling/alpha"] = self.model.alpha.clone().detach()
            logs["scaling/scale"] = self.model.unit_cell_.scale.clone().detach()
        return logs


class FMPSTrainer(BaseTrainer):
    """
    Trainer for general models. It inherits from BaseTrainer and implements the evaluation functions for large scale models.
    """

    def eval_model(self, noisy_samples, timesteps, timesteps_scaled):
        model_pred = eval_model(self.model, noisy_samples, timesteps, timesteps_scaled)
        return model_pred

    def sample_images(self, accelerator: Accelerator, **kwargs):
        self.model.eval()
        latent_scaling = (
            self.config.model.latent_scaling
            if hasattr(self.config.model, "latent_scaling")
            else None
        )

        if self.vae is not None:
            vae = accelerator.unwrap_model(self.vae)
        else:
            vae = None

        model_pipeline = FlowDiffPipeline(
            unet=accelerator.unwrap_model(self.model),
            scheduler=self.noise_scheduler,
            vae=vae,
            latent_scaling=latent_scaling,
        ).to(accelerator.device)
        ema_model_pipeline = FlowDiffPipeline(
            unet=accelerator.unwrap_model(self.ema_model),
            scheduler=self.noise_scheduler,
            vae=vae,
            latent_scaling=latent_scaling,
        ).to(accelerator.device)

        if self.is_image:
            evaluate_fmps(self.config, model_pipeline, wandb_chart_name="samples/model")
            evaluate_fmps(
                self.config,
                ema_model_pipeline,
                wandb_chart_name="samples/ema_model",
            )
        else:
            fig = generate_samples(
                seed=self.config.seed,
                pipeline=model_pipeline,
                is_image=self.is_image,
            )
            wandb.log({"samples/default": wandb.Image(fig)})
        self.model.train()

    def compute_metrics(self, accelerator: Accelerator, **kwargs):
        # FIXME: THIS IS BROKEN, COMMENTING IT OUT
        return {}

        # use ema model to compute FID, IS etc.
        ema_model_pipeline = FlowDiffPipeline(
            unet=accelerator.unwrap_model(self.ema_model),
            scheduler=self.noise_scheduler,
        ).to(accelerator.device)
        # create data loader separate from the training data loader
        metrics_dataloader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.config.trainer.eval_batch_size,
            shuffle=False,
            num_workers=self.config.trainer.num_workers,
            drop_last=True,
        )

        if self.is_image:
            metrics = compute_sample_metrics(
                dataloader=metrics_dataloader,
                pipeline=ema_model_pipeline,
                n_samples=self.config.trainer.n_samples_for_metrics,
                num_inf_timesteps=self.config.scheduler.num_inference_steps,
                batch_size=self.config.trainer.eval_batch_size,
                seed=self.config.seed,
                device=accelerator.device,
            )
        else:
            metrics = {}
        return metrics


def compute_gradient_norm(parameters):
    total_norm = 0
    for p in parameters:
        if p.grad is None:
            continue
        param_norm = p.grad.data.norm(2)
        total_norm += param_norm.item() ** 2
    total_norm = total_norm ** (0.5)
    return total_norm


class VAETrainer:

    def __init__(
        self,
        model,
        train_dataset,
        lr,
        beta,
        num_epochs,
        weight_decay,
        batch_size,
        lr_warmup_steps,
        clip_grad_norm,
        n_reconstructions,
        log_recons_every_iters,
        n_samples,
        train_log_every_iters,
        log_samples_every_iters,
        data_shape,
        num_workers,
    ):
        self.model = model
        self.train_dataset = train_dataset
        self.lr = lr
        self.beta = beta
        self.num_epochs = num_epochs
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.lr_warmup_steps = lr_warmup_steps
        self.clip_grad_norm = clip_grad_norm
        self.n_reconstructions = n_reconstructions
        self.log_recons_every_iters = log_recons_every_iters
        self.n_samples = n_samples
        self.train_log_every_iters = train_log_every_iters
        self.log_samples_every_iters = log_samples_every_iters
        self.data_shape = data_shape
        self.num_workers = num_workers

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        self.train_dataloader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=self.num_workers,
        )

        self.lr_scheduler = get_cosine_schedule_with_warmup(
            optimizer=self.optimizer,
            num_warmup_steps=self.lr_warmup_steps,
            num_training_steps=(len(self.train_dataloader) * self.num_epochs),
        )

    def train(self):
        self.model.train()  # Set the model to training mode
        self.model.to("cuda")
        wandb.watch(self.model, log="all")
        global_step = 0
        progress_bar = tqdm(total=len(self.train_dataloader) * self.num_epochs)
        progress_bar.set_description(f"Step {global_step}")
        for epoch in range(self.num_epochs):
            for i, batch in enumerate(self.train_dataloader):
                if not type(batch) == torch.Tensor and "image" in batch:
                    batch = batch["image"]
                batch = batch.to("cuda")
                self.optimizer.zero_grad()
                output = self.model(batch, beta=self.beta)
                loss = output.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.clip_grad_norm
                )
                self.optimizer.step()
                self.lr_scheduler.step()

                logs = {
                    "vae/loss": output.loss.item(),
                    "vae/loss_recon": -output.loss_recon.item(),
                    "vae/loss_kl": output.loss_kl.item(),
                    "vae/grad_norm": self.compute_grad_norm(),
                    "vae/lr": self.lr_scheduler.get_last_lr()[0],
                    "global_step": global_step,
                    "epoch": epoch,
                }
                # just use selected key-value pairs
                logs_progress_bar = {
                    k: logs[k] for k in ["vae/loss", "vae/loss_recon", "vae/loss_kl"]
                }
                progress_bar.set_postfix(**logs_progress_bar)

                is_last_step = (
                    epoch == self.num_epochs - 1 and i == len(self.train_dataloader) - 1
                )

                if global_step % self.log_recons_every_iters == 0 or is_last_step:
                    mean_p_x_z, q_z_x_loc, x_gt = self.get_reconstructions(
                        n_reconstructions=self.n_reconstructions
                    )
                    mean_p_x_z, q_z_x_loc, x_gt = (
                        mean_p_x_z.detach().cpu().numpy(),
                        q_z_x_loc.detach().cpu().numpy(),
                        x_gt.detach().cpu().numpy(),
                    )
                    x_gt_recon_list = []
                    x_gt = vec_to_img(x_gt, self.data_shape)
                    mean_p_x_z = vec_to_img(mean_p_x_z, self.data_shape)
                    for i in range(x_gt.shape[0]):
                        x_gt_recon_list.append(x_gt[i])
                        x_gt_recon_list.append(mean_p_x_z[i])
                    x_gt_recon = np.stack(x_gt_recon_list, axis=0)
                    if len(self.data_shape) > 1:
                        fig = plot_image_grid(
                            imgs=x_gt_recon,
                            nrow=int(
                                np.sqrt(x_gt_recon.shape[0] / 2) * 2
                            ),  # img and recon
                        )
                    else:
                        fig = plot_2d_reconstructions(x_recon=mean_p_x_z, x_gt=x_gt)
                    logs["vae/reconstructions"] = wandb.Image(fig)
                    plt.close(fig)
                    # TODO: z_dim typically > 2, this makes no sense. how to visualise the latent space if at all?
                    # fig = plot_2d_samples(q_z_x_loc)
                    # logs["vae/latent_z"] = wandb.Image(fig)
                    # plt.close(fig)

                if global_step % self.log_samples_every_iters == 0 or is_last_step:
                    # print("Sampling...")
                    if is_last_step:
                        print("Sampling at last step!")
                    samples = (
                        self.get_samples(n_samples=self.n_samples)
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    if len(self.data_shape) > 1:
                        fig = plot_image_grid(
                            imgs=vec_to_img(samples, self.data_shape),
                            nrow=int(np.sqrt(samples.shape[0])),
                        )
                    else:
                        fig = plot_2d_samples(samples)
                    # print("Sampling complete.")
                    logs["vae/samples"] = wandb.Image(fig)
                    plt.close(fig)

                if (
                    global_step % self.train_log_every_iters == 0
                    or global_step % self.log_recons_every_iters == 0
                    or is_last_step
                ):
                    if is_last_step:
                        print("logging at last step")
                    wandb.log(logs, step=global_step)

                    # TODO log original data distribution
                    # TODO could log: one sample reconstruction
                    # TODO could log: sampling/generative process of VAE. we want: good reconstructions, but poor sampling
                    # TODO remove outliers from training dataset

                global_step += 1
                progress_bar.update(1)

        print("Saving VAE model...")
        # TODO the name of the saved VAE is currently diffusion_pytorch_model.safetensors --> change this
        print("wandb.run.dir: ", wandb.run.dir)
        # save the VAE model in the very last step
        self.model.save_pretrained(
            wandb.run.dir, safe_serialization=False
        )  # just saves to local directory
        # wandb.save(
        #     os.path.join(wandb.run.dir, "*")
        # )  # make sure that the model actually gets uploaded to wandb   // diffusion_pytorch_model.bin
        print("VAE model saved.")

    def compute_grad_norm(self):
        total_norm = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** (1.0 / 2)
        return total_norm

    def get_reconstructions(self, n_reconstructions=10000):
        with torch.no_grad():
            train_dataloader = torch.utils.data.DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                drop_last=True,
            )
            mean_p_x_z_list, q_z_x_loc_list, batch_list = [], [], []
            for i, batch in enumerate(train_dataloader):
                if not type(batch) == torch.Tensor and "image" in batch:
                    batch = batch["image"]
                batch = batch.to(self.model.device)
                output = self.model(batch, beta=self.beta)
                mean_p_x_z = output.mean_p_x_z
                mean_p_x_z_list.append(mean_p_x_z)
                q_z_x_loc = output.q_z_x.loc
                q_z_x_loc_list.append(q_z_x_loc)
                batch_list.append(batch)
                if len(mean_p_x_z_list) * mean_p_x_z.shape[0] > n_reconstructions:
                    break
            mean_p_x_z = torch.cat(mean_p_x_z_list, dim=0)
            mean_p_x_z = mean_p_x_z[:n_reconstructions]
            mean_p_x_z = mean_p_x_z
            q_z_x_loc = torch.cat(q_z_x_loc_list, dim=0)
            q_z_x_loc = q_z_x_loc[:n_reconstructions]
            q_z_x_loc = q_z_x_loc
            x_gt = torch.cat(batch_list, dim=0)
            x_gt = x_gt[:n_reconstructions]
            return mean_p_x_z, q_z_x_loc, x_gt

    def get_samples(self, n_samples=10000):
        with torch.no_grad():
            batch_size = 100
            assert n_samples >= batch_size
            samples_list = []
            for i in range(n_samples // batch_size):
                z = torch.randn(n_samples, self.model.z_dim, device=self.model.device)
                samples = self.model.decode(z)
                samples_list.append(samples)
            return samples
