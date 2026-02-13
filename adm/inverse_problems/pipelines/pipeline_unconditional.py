from typing import List, Optional, Tuple, Union
import copy
import torch
import numpy as np
from tqdm import tqdm

from diffusers.utils.torch_utils import randn_tensor
from diffusers.pipelines import DiffusionPipeline, ImagePipelineOutput
from diffusers import DDPMScheduler, DDIMScheduler

from adm.schedulers.scheduling_flow_matching import FlowMatchingScheduler
from adm.models.eval_model import eval_model


class FlowDiffPipeline(DiffusionPipeline):
    """
    Pipeline for DDPM/DDIM diffusion models as well as flow matching models. Copied from DDPMPipeline in diffusers.
    Our flow matching schedulers are fully compatible with the diffusers DDPM/DDIM pipelines.
    """

    def __init__(self, unet, scheduler, vae=None, latent_scaling=None):
        super().__init__()
        assert isinstance(
            scheduler, (DDPMScheduler, DDIMScheduler, FlowMatchingScheduler)
        ), f"FlowDiffPipeline only supports DDPMScheduler, DDIMScheduler and FlowMatchingScheduler, got {type(scheduler)}"
        self.register_modules(unet=unet, scheduler=scheduler, vae=vae)
        self.latent_scaling = latent_scaling

    @torch.no_grad()
    def __call__(
        self,
        batch_size: int = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        num_inference_steps: int = 1000,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
    ) -> Union[ImagePipelineOutput, Tuple]:
        r"""
        The call function to the pipeline for generation.

        Args:
            batch_size (`int`, *optional*, defaults to 1):
                The number of images to generate.
            generator (`torch.Generator`, *optional*):
                A [`torch.Generator`](https://pytorch.org/docs/stable/generated/torch.Generator.html) to make
                generation deterministic.
            num_inference_steps (`int`, *optional*, defaults to 1000):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference.
            output_type (`str`, *optional*, defaults to `"pil"`):
                The output format of the generated image. Choose between `PIL.Image` or `np.array` or `torch.tensor`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~pipelines.ImagePipelineOutput`] instead of a plain tuple.

        Returns:
            [`~pipelines.ImagePipelineOutput`] or `tuple`:
                If `return_dict` is `True`, [`~pipelines.ImagePipelineOutput`] is returned, otherwise a `tuple` is
                returned where the first element is a list with the generated images
        """
        # Sample gaussian noise to begin loop
        if hasattr(self.unet.config, "input_shape"):
            # Our self defined models should all have an `input_shape` attribute
            image_shape = (batch_size, *self.unet.config.input_shape)
            # If samples have dimension (ch, h, w) assume it's an image
            is_image = len(self.unet.config.input_shape) == 3
        elif hasattr(self.unet, "latent_shape"):
            # Latent diffusion models have `latent_shape` attribute
            image_shape = (batch_size, *self.unet.latent_shape)
            is_image = len(self.unet.latent_shape) == 3
        else:
            # Huggingface model and DiT don't have attr `input_shape`
            imsize = (
                (self.unet.config.sample_size, self.unet.config.sample_size)
                if isinstance(self.unet.config.sample_size, int)
                else self.unet.config.sample_size
            )
            image_shape = (batch_size, self.unet.config.in_channels, *imsize)
            # Huggingface models are always for images
            is_image = True

        if self.device.type == "mps":
            # randn does not work reproducibly on mps
            image = randn_tensor(
                image_shape, generator=generator, dtype=self.unet.dtype
            )
            image = image.to(self.device)
        else:
            image = randn_tensor(
                image_shape,
                generator=generator,
                device=self.device,
                dtype=self.unet.dtype,
            )

        # set step values, move to correct device
        self.scheduler.set_timesteps(num_inference_steps)
        self.scheduler.timesteps = self.scheduler.timesteps.to(self.device)
        self.unet.eval()

        self.logs = {"trace": [], "solver_stats": []}

        for t in self.progress_bar(self.scheduler.timesteps):
            # 1. predict noise model_output
            # model_output = self.unet(image, t)
            # if not isinstance(model_output, torch.Tensor):
            #     model_output = model_output.sample
            model_output = eval_model(self.unet, image, t, None)

            # 2. compute previous image: x_t -> x_t-1
            image = self.scheduler.step(
                model_output, t, image, generator=generator
            ).prev_sample

            if hasattr(self.scheduler, "model"):
                # Implicit scheduler if it holds a model
                self.logs["solver_stats"].append(self.scheduler.solver_stats)
                self.logs["trace"].append(self.scheduler.trace)

        if self.vae is not None:
            # Decode the latent images using the VAE decoder
            print("Decoding latent images using VAE...")
            with torch.no_grad():
                image = self.vae.decode(image / self.latent_scaling).sample

        if is_image:
            image = (image / 2 + 0.5).clamp(0, 1)
            image = image.cpu().permute(0, 2, 3, 1)
        else:
            image = image.cpu()

        if not return_dict:
            return (image,)

        return ImagePipelineOutput(images=image)

    @torch.no_grad()
    def generate_samples(
        self,
        num_samples: int,
        batch_size: int = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        num_inference_steps: int = 1000,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
        return_latents: bool = False,
    ) -> Union[ImagePipelineOutput, Tuple]:
        r"""
        Generate multiple samples in batches, decoding all latents at the end.

        Args:
            num_samples (`int`):
                The total number of images to generate.
            batch_size (`int`, *optional*, defaults to 1):
                The number of images to generate per batch.
            generator (`torch.Generator`, *optional*):
                A [`torch.Generator`](https://pytorch.org/docs/stable/generated/torch.Generator.html) to make
                generation deterministic.
            num_inference_steps (`int`, *optional*, defaults to 1000):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference.
            output_type (`str`, *optional*, defaults to `"pil"`):
                The output format of the generated image. Choose between `PIL.Image` or `np.array` or `torch.tensor`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~pipelines.ImagePipelineOutput`] instead of a plain tuple.

        Returns:
            [`~pipelines.ImagePipelineOutput`] or `tuple`:
                If `return_dict` is `True`, [`~pipelines.ImagePipelineOutput`] is returned, otherwise a `tuple` is
                returned where the first element is a list with the generated images
        """
        # Determine image shape
        if hasattr(self.unet.config, "input_shape"):
            single_shape = self.unet.config.input_shape
            is_image = len(single_shape) == 3
        elif hasattr(self.unet, "latent_shape"):
            single_shape = self.unet.latent_shape
            is_image = len(single_shape) == 3
        else:
            imsize = (
                (self.unet.config.sample_size, self.unet.config.sample_size)
                if isinstance(self.unet.config.sample_size, int)
                else self.unet.config.sample_size
            )
            single_shape = (self.unet.config.in_channels, *imsize)
            is_image = True

        # Set up scheduler and model
        self.scheduler.set_timesteps(num_inference_steps)
        self.scheduler.timesteps = self.scheduler.timesteps.to(self.device)
        self.unet.eval()

        self.logs = {"trace": [], "solver_stats": []}

        # Collect all latent samples
        all_latents = []
        num_batches = (num_samples + batch_size - 1) // batch_size  # Ceiling division

        for batch_idx in tqdm(range(num_batches), desc="Generating samples"):
            # Handle last batch potentially being smaller
            current_batch_size = min(batch_size, num_samples - batch_idx * batch_size)
            image_shape = (current_batch_size, *single_shape)

            # Sample gaussian noise
            if self.device.type == "mps":
                image = randn_tensor(
                    image_shape, generator=generator, dtype=self.unet.dtype
                )
                image = image.to(self.device)
            else:
                image = randn_tensor(
                    image_shape,
                    generator=generator,
                    device=self.device,
                    dtype=self.unet.dtype,
                )

            # Run denoising loop
            for t in tqdm(
                self.scheduler.timesteps, desc=f"Batch {batch_idx + 1}/{num_batches}"
            ):
                model_output = eval_model(self.unet, image, t, None)
                image = self.scheduler.step(
                    model_output, t, image, generator=generator
                ).prev_sample

                if hasattr(self.scheduler, "model"):
                    # Implicit scheduler if it holds a model
                    self.logs["solver_stats"].append(self.scheduler.solver_stats)
                    self.logs["trace"].append(self.scheduler.trace)

            all_latents.append(image)

        # Concatenate all latent samples
        all_latents = torch.cat(all_latents, dim=0)

        if self.vae is not None and return_latents:
            return all_latents

        # Decode all latents at once using VAE (if present)
        if self.vae is not None:
            print(f"Decoding {num_samples} latent images using VAE...")
            # Decode in batches to avoid OOM
            decoded_images = []
            for i in tqdm(range(0, num_samples, batch_size), desc="Decoding latents"):
                decoded_batch = self.decode_latents(all_latents[i : i + batch_size])
                decoded_images.append(decoded_batch)
            image = torch.cat(decoded_images, dim=0)
        else:
            image = all_latents

        if not return_dict:
            return (image,)

        return ImagePipelineOutput(images=image)

    def decode_latents(self, latents):
        if self.vae is not None:
            image = self.vae.decode(latents / self.latent_scaling).sample
        else:
            image = latents

        image = (image / 2 + 0.5).clamp(0, 1)
        return image
