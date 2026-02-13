import torch
import os
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from typing import Dict, Callable, Optional
import torch.optim as optim
from models.unit_cells.aoc_cell.calibration.data import create_dataloader


class ClosedLoopAOCTrainer:
    """
    Trainer class for the ClosedLoopAOC model.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        train_data,
        val_data,
        config: Dict[str, any] = None,
        device: str = "cuda",
        log_interval: int = 100,
        save_dir: str = "checkpoints",
    ):
        self.model = model
        self.config = config
        self.device = device
        self.log_interval = log_interval
        self.save_dir = save_dir

        # Create dataloaders for train, val, test (now including targets)
        self.train_loader = create_dataloader(
            train_data,
            batch_size=config.batch_size,
            shuffle=True,
            device="cuda",
        )

        self.val_loader = create_dataloader(
            val_data,
            batch_size=config.batch_size,
            shuffle=False,
            device="cuda",
        )

        # Create save directory
        os.makedirs(save_dir, exist_ok=True)

        # Default optimizer if none provided
        self.optimizer = optim.Adam(model.parameters(), lr=1e-3)
        self.scheduler = optim.lr_scheduler.StepLR(
                    optimizer=optim.Adam(model.parameters(), lr=config.lr),
                    step_size=10,
                    gamma=0.1,
                )

        # Training history
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "learning_rate": [],
            "epoch_times": [],
        }

        self.current_epoch = 0
        self.best_val_loss = float("inf")

    def _compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute loss for a batch."""
        alpha = batch["alpha"]
        beta = batch["beta"]
        matrix = batch["matrix"]
        bias = batch["bias"]

        # Forward pass
        fixed_point = self.model(alpha, beta, matrix, bias)

        # Compute loss
        targets = batch["targets"]
        loss = torch.nn.functional.mse_loss(fixed_point, targets)

        if self.config.reg_output_indices is not None:
            start = self.config.output_indices[0]
            end = self.config.output_indices[1] + 1
            loss += self.config.reg_output_indices * torch.nn.functional.mse_loss(
                fixed_point[:, start:end], targets[:, start:end]
            )

        return loss

    def train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        start_time = time.time()

        # Create progress bar
        pbar = tqdm(
            enumerate(self.train_loader),
            total=len(self.train_loader),
            desc=f"Epoch {self.current_epoch+1}",
            leave=False,
        )

        for batch_idx, batch in pbar:
            # Zero gradients
            self.optimizer.zero_grad()

            # Compute loss
            loss = self._compute_loss(batch)

            # Backward pass
            loss.backward()

            # Update parameters
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            # Update progress bar
            pbar.set_postfix(
                {
                    "Loss": f"{loss.item():.6f}",
                    "Avg Loss": f"{total_loss/num_batches:.6f}",
                }
            )

        pbar.close()
        epoch_time = time.time() - start_time
        avg_loss = total_loss / num_batches

        return avg_loss, epoch_time

    def validate(self) -> float:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        # Add progress bar for validation too
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation", leave=False)

            for batch in pbar:
                loss = self._compute_loss(batch)
                total_loss += loss.item()
                num_batches += 1

                # Update progress bar
                pbar.set_postfix(
                    {
                        "Val Loss": f"{loss.item():.6f}",
                        "Avg Val Loss": f"{total_loss/num_batches:.6f}",
                    }
                )

            pbar.close()

        avg_loss = total_loss / num_batches
        return avg_loss

    def train(
        self, num_epochs: int, save_best: bool = True, save_every: Optional[int] = None
    ):
        """
        Main training loop.

        Args:
            num_epochs: Number of epochs to train
            save_best: Whether to save the best model based on validation loss
            save_every: Save checkpoint every N epochs (optional)
        """
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Device: {self.device}")

        for epoch in range(num_epochs):
            self.current_epoch = epoch

            # Train
            train_loss, epoch_time = self.train_epoch()

            # Validate
            val_loss = self.validate()

            # Update scheduler
            if self.scheduler is not None:
                self.scheduler.step()

            # Record history
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["learning_rate"].append(self.optimizer.param_groups[0]["lr"])
            self.history["epoch_times"].append(epoch_time)

            # Print epoch summary
            print(
                f"Epoch {epoch+1}/{num_epochs} - "
                f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, "
                f'LR: {self.optimizer.param_groups[0]["lr"]:.2e}, '
                f"Time: {epoch_time:.2f}s"
            )

            # Save best model
            if save_best and val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(os.path.join(self.save_dir, "best_model.pt"))
                print(f"New best model saved with val_loss: {val_loss:.6f}")

            # Save periodic checkpoint
            if save_every is not None and (epoch + 1) % save_every == 0:
                self.save_checkpoint(
                    os.path.join(self.save_dir, f"checkpoint_epoch_{epoch+1}.pt")
                )

        print("Training completed!")
        self.plot_training_history()

    def save_checkpoint(self, filepath: str):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.state_dict() if self.scheduler else None
            ),
            "history": self.history,
            "best_val_loss": self.best_val_loss,
        }
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if self.scheduler and checkpoint["scheduler_state_dict"]:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.current_epoch = checkpoint["epoch"]
        self.history = checkpoint["history"]
        self.best_val_loss = checkpoint["best_val_loss"]

        print(f"Checkpoint loaded from {filepath}")

    def plot_training_history(self):
        """Plot training history."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))

        epochs = range(1, len(self.history["train_loss"]) + 1)

        # Loss plot
        ax1.plot(epochs, self.history["train_loss"], "b-", label="Train Loss")
        ax1.plot(epochs, self.history["val_loss"], "r-", label="Val Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Training and Validation Loss")
        ax1.legend()
        ax1.grid(True)

        # Learning rate plot
        ax2.plot(epochs, self.history["learning_rate"], "g-")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Learning Rate")
        ax2.set_title("Learning Rate Schedule")
        ax2.set_yscale("log")
        ax2.grid(True)

        # Epoch time plot
        ax3.plot(epochs, self.history["epoch_times"], "orange")
        ax3.set_xlabel("Epoch")
        ax3.set_ylabel("Time (seconds)")
        ax3.set_title("Training Time per Epoch")
        ax3.grid(True)

        # Loss statistics textbox
        train_loss_stats = f"""Train Loss Stats:
        Min: {min(self.history['train_loss']):.4f}
        Max: {max(self.history['train_loss']):.4f}
        Final: {self.history['train_loss'][-1]:.4f}

        Val Loss Stats:
        Min: {min(self.history['val_loss']):.4f}
        Max: {max(self.history['val_loss']):.4f}
        Final: {self.history['val_loss'][-1]:.4f}"""

        ax4.text(
            0.1,
            0.9,
            train_loss_stats,
            transform=ax4.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )
        ax4.set_title("Training Statistics")
        ax4.axis("off")

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, "training_history.png"), dpi=200)
        plt.show()
