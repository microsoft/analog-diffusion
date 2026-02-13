import os
import torch
import numpy as np
import wandb
from tqdm import tqdm
import matplotlib.pyplot as plt
from diffusers.optimization import get_cosine_schedule_with_warmup

from adm.utils.utils import (
    plot_image_grid,
    vec_to_img,
)
from adm.utils.data_utils.get_dataset import plot_2d_samples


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
                }
                # just use selected key-value pairs
                logs_progress_bar = {
                    k: logs[k] for k in ["vae/loss", "vae/loss_recon", "vae/loss_kl"]
                }
                progress_bar.set_postfix(**logs_progress_bar)

                if global_step % self.log_recons_every_iters == 0:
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
                        fig = plot_2d_samples(mean_p_x_z)
                    logs["vae/reconstructions"] = wandb.Image(fig)
                    plt.close(fig)

                if global_step % self.log_samples_every_iters == 0:
                    # print("Sampling...")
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
                ):
                    wandb.log(logs, step=global_step)

                global_step += 1
                progress_bar.update(1)

        print("Saving VAE model...")
        # Save model directly to wandb.run.dir for backward compatibility
        self.model.save_pretrained(wandb.run.dir, safe_serialization=False)
        
        # Files in wandb.run.dir are automatically synced by wandb
        # Force immediate sync by calling wandb.save with full paths
        wandb.save(os.path.join(wandb.run.dir, "diffusion_pytorch_model.bin"), policy="now")
        wandb.save(os.path.join(wandb.run.dir, "config.json"), policy="now")
        wandb.save(os.path.join(wandb.run.dir, "vae.yaml"), policy="now")
        
        print(f"VAE model saved and uploaded to wandb.")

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
                z = torch.randn(batch_size, self.model.z_dim, device=self.model.device)
                samples = self.model.decode(z)
                samples_list.append(samples)
            samples = torch.cat(samples_list, dim=0)
            return samples
