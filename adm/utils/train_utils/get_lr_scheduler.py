import torch
from torch.optim.lr_scheduler import LambdaLR
from omegaconf import DictConfig

from diffusers.optimization import get_cosine_schedule_with_warmup


def get_lr_scheduler(
    config: DictConfig, optimizer: torch.optim.Optimizer
) -> torch.optim.lr_scheduler._LRScheduler:
    """
    Get learning rate scheduler.
    """
    if config.trainer.lr_scheduler is None:
        # No scheduler
        lr_lambda = lambda lr: lr
        return LambdaLR(optimizer, lr_lambda, -1)

    name = config.trainer.lr_scheduler.name
    args = config.trainer.lr_scheduler.args
    if name == "cosine-warmup":
        scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_training_steps=config.trainer.total_train_steps,
            **args,
        )
    else:
        scheduler = eval(f"torch.optim.lr_scheduler.{name}")(optimizer, **args)

    return scheduler
