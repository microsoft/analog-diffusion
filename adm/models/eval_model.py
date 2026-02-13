"""
Main module to evaluate models. This repository contains different models with varying input and output structures.
For maximum flexibility, this module provides a function to evaluate the model based on its type.
Models should exclusively be called through eval model.
"""


def eval_model(model, noisy_samples, timesteps, timesteps_scaled):
    """
    Account for all models here. This is cumbersome but necessary as the models have different input and output structures.
    """
    model_type = type(model).__name__

    if model_type in ["DigitalTwinWeightTied", "LatentDigitalTwinWeightTied"]:
        # Timesteps need to be scaled to [0, 1]; conditioning for DEQ injection
        model_pred = model(noisy_samples, timesteps_scaled, conditioning=noisy_samples)
    elif model_type in ["DiT", "UNet2DModel"]:
        # DiT/UNet2DModel expects timesteps in int[0, 1000]]
        model_pred = model(noisy_samples, timesteps * 1000).sample
    elif model_type == "MLPMixerNew":
        model_pred = model(noisy_samples, timesteps * 1000)
    else:
        model_pred = model(noisy_samples, timesteps)
    return model_pred
