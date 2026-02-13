from typing import List
import torch


def activation_regularization(fp_trajectory: List[torch.Tensor], max_value: float = 1.0) -> torch.Tensor:
    """
    Regularization term for the activation values in the fixed point trajectory.
    Encourages the activations to stay within a specified range.

    Args:
        fp_trajectory (List[torch.Tensor]): List of tensors representing the fixed point trajectory.
        max_value (float): Maximum allowed value for the activations.

    Returns:
        torch.Tensor: Regularization loss value.
    """
    activations = torch.cat(fp_trajectory, dim=0).abs()
    loss = torch.where(activations > max_value, (activations - max_value)**2, 0)
    return loss.mean()