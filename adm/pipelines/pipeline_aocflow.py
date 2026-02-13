from matplotlib import image
import torch
from typing import Union, Optional, List, Tuple

from diffusers.utils.torch_utils import randn_tensor
from diffusers.pipelines.pipeline_utils import ImagePipelineOutput
from diffusers.pipelines.ddpm import DDPMPipeline

import numpy as np


class AOCFlowPipeline(DDPMPipeline):
    """
    Standard DDIM/DDPM pipeline but allows continuing taking steps after reaching t=0 as on AOC we always run until a fixed point i.e. t->-infty.
    If `aoc_iters=None` (default) this is exactly the DDIM/DDPM pipeline.
    """

    @torch.no_grad()
    def __call__(
        self,
        batch_size: int = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        num_inference_steps: Optional[int] = None,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
        return_intermediate: bool = False,
        num_overiterations: int = 0,
        **model_kwargs,
    ) -> Union[ImagePipelineOutput, Tuple]:
        r"""
        The call function to the pipeline for generation.

        Args:
            batch_size (`int`, *optional*, defaults to 1):
                The number of images to generate.
            data_type (`str`, *optional*, defaults to `"image"`):
                The type of data to generate. Choose between `"image"` and `"1d"`.
            generator (`torch.Generator`, *optional*):
                A [`torch.Generator`](https://pytorch.org/docs/stable/generated/torch.Generator.html) to make
                generation deterministic.
            num_inference_steps (`int`, *optional*, defaults to 1000):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference.
            output_type (`str`, *optional*, defaults to `"pil"`):
                The output format of the generated image. Choose between `PIL.Image` or `np.array`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~pipelines.ImagePipelineOutput`] instead of a plain tuple.

        Example:

        ```py
        >>> from diffusers import DDPMPipeline

        >>> # load model and scheduler
        >>> pipe = DDPMPipeline.from_pretrained("google/ddpm-cat-256")

        >>> # run pipeline in inference (sample random noise and denoise)
        >>> image = pipe().images[0]

        >>> # save image
        >>> image.save("ddpm_generated_image.png")
        ```

        Returns:
            [`~pipelines.ImagePipelineOutput`] or `tuple`:
                If `return_dict` is `True`, [`~pipelines.ImagePipelineOutput`] is returned, otherwise a `tuple` is
                returned where the first element is a list with the generated images
        """

        assert (
            num_inference_steps is None
        ), "For aoc models `num_inference_steps` is determined by model, set to `None`."
        num_inference_steps = self.unet.config.num_inference_steps

        # Sample x_T
        image_shape = (batch_size, *self.unet.config.input_shape)
        image = randn_tensor(image_shape, generator=generator, device=self.device)
        if type(self.unet).__name__ == "LatentDigitalTwinWeightTied":
            # remember base distribution sample
            image_base = image.clone()

        # set step values
        self.scheduler.set_timesteps(num_inference_steps)

        self.logs = {"abs_trace": [], "solver_stats": []}

        for i in self.progress_bar(range(num_inference_steps + num_overiterations)):
            if i < num_inference_steps:
                t = self.scheduler.timesteps[i].to(image.device)
            else:
                # When overiterating assume t=t_end for the remaining steps
                t = self.scheduler.timesteps[-1].to(image.device)

            # Normalize timesteps to [0, 1]
            if max(self.scheduler.timesteps) > 1:
                t_normalized = t / self.scheduler.config.num_train_timesteps
            else:
                t_normalized = t

            model_kwargs["conditioning"] = image

            if hasattr(self.scheduler, "model"):
                # Not used for implicit schedulers
                model_output = None
            else:
                model_output = self.unet(image, t_normalized, **model_kwargs)

            # 2. compute previous image: x_t -> x_t-1
            image = self.scheduler.step(
                model_output, t, image, generator=generator
            ).prev_sample

            if hasattr(self.scheduler, "model"):
                # In implicit models self.scheduler holds a self.model but its only a deepcopy of self.unet
                self.logs["abs_trace"].append(
                    self.scheduler.model.solver_stats["trace"]
                )
                self.logs["solver_stats"].append(self.scheduler.model.solver_stats)

        if type(self.unet).__name__ == "LatentDigitalTwinWeightTied":
            # taking the mean of p(x|z)
            image = self.unet.decode(image)
            # in addition: just decode the starting point. these are samples from just the VAE, without the diffusion model
            image_vae = self.unet.decode(image_base)
            self.logs["images_vae"] = image_vae

        # If samples have dimension (ch, h, w) assume it's an image
        is_image = len(self.unet.config.input_shape) == 3
        if is_image:
            image = (image / 2 + 0.5).clamp(0, 1)
            image = image.cpu().permute(0, 2, 3, 1).numpy()
            image_vae = (image_vae / 2 + 0.5).clamp(0, 1)
            image_vae = image_vae.cpu().permute(0, 2, 3, 1).numpy()
        else:
            image = image.cpu().numpy()
            if type(self.unet).__name__ == "LatentDigitalTwinWeightTied":
                image_vae = image_vae.cpu().numpy()

        if is_image and output_type == "pil":
            image = self.numpy_to_pil(image)
            if type(self.unet).__name__ == "LatentDigitalTwinWeightTied":
                image_vae = self.numpy_to_pil(image_vae)

        if not return_dict:
            return (image,)


        return ImagePipelineOutput(images=image)
