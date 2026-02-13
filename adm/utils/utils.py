import os
from typing import Union
import matplotlib.pyplot as plt
import yaml
import argparse
import wandb
import torch
from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig
import numpy as np

from adm.utils.data_utils.get_dataset import plot_2d_samples
from adm.utils.plot_utils.plots import plot_image_grid, make_grid


def print_config(configdict: Union[dict, DictConfig, argparse.Namespace]):
    if isinstance(configdict, argparse.Namespace):
        configdict = OmegaConf.create(vars(configdict))
    configdict = OmegaConf.to_container(configdict, resolve=True)
    print(yaml.dump(configdict, allow_unicode=True, default_flow_style=False))


def generate_samples(
    pipeline, seed=1, is_image=False, name="default", **pipeline_kwargs
):
    # Sample some images from random noise (this is the backward diffusion process).
    # The default pipeline output type is `List[PIL.Image]`
    images = pipeline(
        batch_size=100 if is_image else 10000,
        generator=torch.manual_seed(seed),
        **pipeline_kwargs,
    ).images

    # Make a grid out of the images
    if is_image:
        fig = plot_image_grid(
            imgs=images,
            nrow=int(np.sqrt(images.shape[0])),
        )
    else:
        fig = plot_2d_samples(images)

    wandb_key = f"samples/{name}"
    wandb.log({wandb_key: wandb.Image(fig)})
    plt.close()
    return ""


def evaluate_fmps(
    config, pipeline, wandb_chart_name, num_inference_steps=None, is_image=True
):
    if not is_image:
        fig = generate_samples(
            pipeline=pipeline,
            seed=config.seed,
            is_image=True,
        )
    else:
        images = pipeline(
            batch_size=config.trainer.eval_batch_size,
            num_inference_steps=(
                num_inference_steps
                if num_inference_steps is not None
                else config.scheduler.num_inference_steps
            ),
            generator=torch.manual_seed(config.seed),
        ).images

        # Make a grid out of the images
        image_grid = make_grid(images, rows=4, cols=4)

        # plot grid
        fig = plt.figure(figsize=(10, 10))
        plt.imshow(image_grid)
        plt.axis("off")

    wandb.log({wandb_chart_name: wandb.Image(fig)})
    plt.close()


def img_to_vec(img):
    return img.view(img.shape[0], -1)


def vec_to_img(vec, img_shape):
    return np.reshape(vec, (vec.shape[0], *img_shape))


def get_save_path(config):
    # directory has name "run-timestamp-wandb_id"
    wandb_id = "-".join(
        os.path.split(os.path.split(wandb.run.dir)[0])[1].split("-")[2:]
    )
    save_path = os.path.join(config.model_save_dir, wandb_id)
    return save_path


def stack_dict_list(dict_list):
    """
    Convert a list of k dicts with values of shape (bs, dim)
    to a dict with values of shape (bs, k, dim)
    """
    if not dict_list:
        return {}

    # Get the keys from the first dictionary
    keys = dict_list[0].keys()

    # Stack values for each key
    stacked_dict = {}
    for key in keys:
        # Extract values for this key from all dictionaries
        values = [d[key] for d in dict_list]
        # Stack along a new dimension (k)
        try:
            stacked_dict[key] = (
                torch.stack(values, dim=1).detach().cpu()
            )  # Creates shape (bs, k, dim)
        except TypeError:
            continue
    return stacked_dict
