import torch
from omegaconf import DictConfig


def get_optimizer(config: DictConfig, model: torch.nn.Module) -> torch.optim.Optimizer:
    """
    Configures torch optimizer.
    """
    if config.model.name == "LatentDigitalTwinWeightTied":
        # FIXME: Heiner: I don't think this is required. if requires_grad is set correctly, this should be redundant.
        optimizer = eval(f"torch.optim.{config.trainer.optimizer['name']}")(
            filter(lambda p: p.requires_grad, model.parameters()),
            **config.trainer.optimizer["args"],
        )
    else:
        optimizer = eval(f"torch.optim.{config.trainer.optimizer['name']}")(
            model.parameters(), **config.trainer.optimizer["args"]
        )
    return optimizer
