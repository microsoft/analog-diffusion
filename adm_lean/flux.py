import os
import json
import argparse
import torch
from huggingface_hub import login as hf_login
from diffusers import FluxPipeline
from PIL import Image
import matplotlib.pyplot as plt
from torchdeq.solver import get_solver
from tqdm import tqdm
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision import transforms

# from adm.utils.eval import plot_fp_convergence

def get_flux_pipe():
    pipe = FluxPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-schnell",
        torch_dtype=torch.bfloat16,
    )
    pipe = pipe.to("cuda")
    return pipe


def sample_explicit_euler(
    pipe, prompt, num_steps=10, height=512, width=512, seed=42, batch_size=1
):
    """Sample using Explicit Euler integration.

    Args:
        pipe: FluxPipeline instance
        prompt: Text prompt for generation
        num_steps: Number of integration steps
        height: Image height
        width: Image width
        seed: Base seed (for batch, seeds will be seed, seed+1, seed+2, ...)
        batch_size: Number of images to generate in parallel
    """
    device = "cuda"
    dtype = pipe.transformer.dtype

    # Encode prompt
    prompt_embeds, pooled_prompt_embeds, text_ids = pipe.encode_prompt(
        prompt=prompt,
        prompt_2=None,
        device=device,
        num_images_per_prompt=batch_size,
    )

    # Calculate latent dimensions
    num_channels = pipe.transformer.config.in_channels // 4
    latent_height = 2 * (height // (pipe.vae_scale_factor * 2))
    latent_width = 2 * (width // (pipe.vae_scale_factor * 2))
    packed_height = latent_height // 2
    packed_width = latent_width // 2
    packed_channels = num_channels * 4

    # Create latents for each sample in batch with different seeds
    latents_list = []
    for b in range(batch_size):
        generator = torch.Generator(device=device).manual_seed(seed + b)
        latent = torch.randn(
            (1, packed_height * packed_width, packed_channels),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        latents_list.append(latent)
    latents = torch.cat(latents_list, dim=0)

    # Prepare image IDs
    latent_image_ids = pipe._prepare_latent_image_ids(
        batch_size,
        packed_height,
        packed_width,
        device,
        dtype,
    )

    # Set timesteps
    pipe.scheduler.set_timesteps(num_steps, device=device)
    timesteps = pipe.scheduler.timesteps
    sigmas = pipe.scheduler.sigmas

    print(f"Sampling with Explicit Euler ({num_steps} steps)")

    with torch.no_grad():
        for i, t in tqdm(
            enumerate(timesteps), total=len(timesteps), desc="Explicit Euler"
        ):
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1]
            dt = sigma_next - sigma

            # Evaluate velocity at current point
            velocity = pipe.transformer(
                hidden_states=latents,
                timestep=t.expand(latents.shape[0]) / 1000,
                guidance=None,
                pooled_projections=pooled_prompt_embeds,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=latent_image_ids,
                return_dict=False,
            )[0]

            # Explicit Euler step: x_{t+dt} = x_t + dt * v(x_t, t)
            latents = latents + dt * velocity

    # Decode
    latents = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor)
    latents = (latents / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    with torch.no_grad():
        images = pipe.vae.decode(latents, return_dict=False)[0]
    images = pipe.image_processor.postprocess(images, output_type="pil")

    return images if batch_size > 1 else images[0]


def sample_implicit_euler(
    pipe,
    prompt,
    num_steps=10,
    height=512,
    width=512,
    seed=42,
    max_fp_iters=5,
    tol=1e-6,
    solver_name="fixed_point_iter",
    warm_start=True,
    batch_size=1,
):
    """Sample using Implicit Euler with fixed-point iteration.

    Args:
        pipe: FluxPipeline instance
        prompt: Text prompt for generation
        num_steps: Number of integration steps
        height: Image height
        width: Image width
        seed: Base seed (for batch, seeds will be seed, seed+1, seed+2, ...)
        max_fp_iters: Maximum fixed-point iterations
        tol: Tolerance for fixed-point convergence
        solver_name: Name of the fixed-point solver
        solver_kwargs: Additional solver arguments
        warm_start: Whether to use warm start
        batch_size: Number of images to generate in parallel
    """
    device = "cuda"
    dtype = pipe.transformer.dtype

    fp_solver = get_solver(solver_name)
    # Solver kwargs for implicit methods
    fp_solver_kwargs = {
        "max_iter": max_fp_iters,
        "tol": tol,
        "stop_mode": "abs",
        "return_final": False,
    }

    # Encode prompt
    prompt_embeds, pooled_prompt_embeds, text_ids = pipe.encode_prompt(
        prompt=prompt,
        prompt_2=None,
        device=device,
        num_images_per_prompt=batch_size,
    )

    # Calculate latent dimensions
    num_channels = pipe.transformer.config.in_channels // 4
    latent_height = 2 * (height // (pipe.vae_scale_factor * 2))
    latent_width = 2 * (width // (pipe.vae_scale_factor * 2))
    packed_height = latent_height // 2
    packed_width = latent_width // 2
    packed_channels = num_channels * 4

    # Create latents for each sample in batch with different seeds
    latents_list = []
    for b in range(batch_size):
        generator = torch.Generator(device=device).manual_seed(seed + b)
        latent = torch.randn(
            (1, packed_height * packed_width, packed_channels),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        latents_list.append(latent)
    latents = torch.cat(latents_list, dim=0)

    # Prepare image IDs
    latent_image_ids = pipe._prepare_latent_image_ids(
        batch_size,
        packed_height,
        packed_width,
        device,
        dtype,
    )

    # Set timesteps
    pipe.scheduler.set_timesteps(num_steps + 1, device=device)
    timesteps = pipe.scheduler.timesteps
    sigmas = pipe.scheduler.sigmas

    print(
        f"Sampling with Implicit Euler ({num_steps} steps, {max_fp_iters} fixed-point iters)"
    )

    stats = []
    traces = []
    with torch.no_grad():
        for i in tqdm(range(len(timesteps) - 1), desc="Implicit Euler"):
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1]
            dt = sigma_next - sigma

            # Get next timestep
            t = timesteps[i]
            t_next = timesteps[i + 1]

            # # Evaluate velocity at current point for warm start
            if warm_start:
                velocity = pipe.transformer(
                    hidden_states=latents,
                    timestep=t.expand(latents.shape[0]) / 1000,
                    guidance=None,
                    pooled_projections=pooled_prompt_embeds,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=latent_image_ids,
                    return_dict=False,
                )[0]

                # Initialize with explicit Euler (warm start)
                x_next = latents + dt * velocity
            else:
                x_next = latents

            trace = []

            # Fixed-point iteration for implicit Euler
            def euler_fp_iter(x):
                # Evaluate velocity at x_next, t_next
                velocity_next = pipe.transformer(
                    hidden_states=x,
                    timestep=t_next.expand(x.shape[0]) / 1000,
                    guidance=None,
                    pooled_projections=pooled_prompt_embeds,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=latent_image_ids,
                    return_dict=False,
                )[0]

                # Implicit Euler update
                x_next = latents + dt * velocity_next
                trace.append(torch.norm(x_next - x).item() / x.shape[0])
                return x_next

            x_next, _, solver_stats = fp_solver(
                euler_fp_iter, x_next.clone(), **fp_solver_kwargs
            )
            stats.append(solver_stats)
            traces.append(trace)

            latents = x_next

    # Decode
    latents = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor)
    latents = (latents / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    with torch.no_grad():
        images = pipe.vae.decode(latents, return_dict=False)[0]
    images = pipe.image_processor.postprocess(images, output_type="pil")

    return (images if batch_size > 1 else images[0]), stats, traces


def sample_crank_nicolson(
    pipe,
    prompt,
    num_steps=10,
    height=512,
    width=512,
    seed=42,
    max_fp_iters=5,
    tol=1e-6,
    solver_name="fixed_point_iter",
    warm_start=True,
    batch_size=1,
):
    """Sample using Crank-Nicolson with fixed-point iteration.

    Args:
        pipe: FluxPipeline instance
        prompt: Text prompt for generation
        num_steps: Number of integration steps
        height: Image height
        width: Image width
        seed: Base seed (for batch, seeds will be seed, seed+1, seed+2, ...)
        max_fp_iters: Maximum fixed-point iterations
        tol: Tolerance for fixed-point convergence
        solver_name: Name of the fixed-point solver
        solver_kwargs: Additional solver arguments
        warm_start: Whether to use warm start
        batch_size: Number of images to generate in parallel
    """
    device = "cuda"
    dtype = pipe.transformer.dtype

    fp_solver = get_solver(solver_name)
    # Solver kwargs for implicit methods
    fp_solver_kwargs = {
        "max_iter": max_fp_iters,
        "tol": tol,
        "stop_mode": "abs",
        "return_final": False,
    }

    # Encode prompt
    prompt_embeds, pooled_prompt_embeds, text_ids = pipe.encode_prompt(
        prompt=prompt,
        prompt_2=None,
        device=device,
        num_images_per_prompt=batch_size,
    )

    # Calculate latent dimensions
    num_channels = pipe.transformer.config.in_channels // 4
    latent_height = 2 * (height // (pipe.vae_scale_factor * 2))
    latent_width = 2 * (width // (pipe.vae_scale_factor * 2))
    packed_height = latent_height // 2
    packed_width = latent_width // 2
    packed_channels = num_channels * 4

    # Create latents for each sample in batch with different seeds
    latents_list = []
    for b in range(batch_size):
        generator = torch.Generator(device=device).manual_seed(seed + b)
        latent = torch.randn(
            (1, packed_height * packed_width, packed_channels),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        latents_list.append(latent)
    latents = torch.cat(latents_list, dim=0)

    # Prepare image IDs
    latent_image_ids = pipe._prepare_latent_image_ids(
        batch_size,
        packed_height,
        packed_width,
        device,
        dtype,
    )

    # Set timesteps
    pipe.scheduler.set_timesteps(num_steps + 1, device=device)
    timesteps = pipe.scheduler.timesteps
    sigmas = pipe.scheduler.sigmas

    print(
        f"Sampling with Crank-Nicolson ({num_steps} steps, {max_fp_iters} fixed-point iters)"
    )

    stats = []
    traces = []
    with torch.no_grad():
        for i in tqdm(range(len(timesteps) - 1), desc="Crank-Nicolson"):
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1]
            dt = sigma_next - sigma

            # Get next timestep
            t = timesteps[i]
            t_next = timesteps[i + 1]

            # Evaluate velocity at current point for crank (and warm start)
            velocity = pipe.transformer(
                hidden_states=latents,
                timestep=t.expand(latents.shape[0]) / 1000,
                guidance=None,
                pooled_projections=pooled_prompt_embeds,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=latent_image_ids,
                return_dict=False,
            )[0]

            if warm_start:
                # Initialize with explicit Euler (warm start)
                x_next = latents + dt * velocity
            else:
                x_next = latents

            trace = []

            # Fixed-point iteration for implicit Euler
            def crank_fp_iter(x):
                # Evaluate velocity at x_next, t_next
                velocity_next = pipe.transformer(
                    hidden_states=x,
                    timestep=t_next.expand(x.shape[0]) / 1000,
                    guidance=None,
                    pooled_projections=pooled_prompt_embeds,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=latent_image_ids,
                    return_dict=False,
                )[0]

                # Implicit Euler update
                x_next = latents + dt * (velocity_next + velocity) / 2
                trace.append(torch.norm(x_next - x).item() / x.shape[0])
                return x_next

            x_next, _, solver_stats = fp_solver(
                crank_fp_iter, x_next.clone(), **fp_solver_kwargs
            )
            stats.append(solver_stats)
            traces.append(trace)

            latents = x_next

    # Decode
    latents = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor)
    latents = (latents / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    with torch.no_grad():
        images = pipe.vae.decode(latents, return_dict=False)[0]
    images = pipe.image_processor.postprocess(images, output_type="pil")

    return (images if batch_size > 1 else images[0]), stats, traces


def get_flux_samples(
    prompt,
    res,
    num_steps,
    fp_iters,
    fp_solver,
    save_path="flux_samples",
    crank_nicolson=False,
    implicit_euler=True,
    seed=42,
):
    fp_solver_kwargs = {
        "max_iter": fp_iters,
        "tol": 1e-6,
        "stop_mode": "abs",
        "return_final": False,
    }

    num_steps_expl = num_steps * fp_iters
    pipe = get_flux_pipe()

    image_explicit_gt = sample_explicit_euler(
        pipe, prompt, num_steps=200, height=res, width=res, seed=seed
    )

    image_explicit = sample_explicit_euler(
        pipe, prompt, num_steps=num_steps, height=res, width=res, seed=seed
    )
    print()

    if implicit_euler:
        image_implicit, stats, traces = sample_implicit_euler(
            pipe,
            prompt,
            num_steps=num_steps,
            height=res,
            width=res,
            seed=seed,
            max_fp_iters=fp_iters,
            tol=None,
            solver_name=fp_solver,
            solver_kwargs=fp_solver_kwargs,
            warm_start=True,
        )
    else:
        image_implicit = Image.new("RGB", (res, res), color="white")
        stats = []
        traces = []

    if crank_nicolson:
        image_crank, stats, traces = sample_crank_nicolson(
            pipe,
            prompt,
            num_steps=num_steps,
            height=res,
            width=res,
            seed=seed,
            max_fp_iters=fp_iters,
            tol=None,
            solver_name=fp_solver,
            solver_kwargs=fp_solver_kwargs,
            warm_start=True,
        )
    else:
        image_crank = Image.new("RGB", (res, res), color="white")

    # Display comparison
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))

    axes[0].imshow(image_explicit_gt)
    axes[0].set_title(f"Explicit Euler \n({200} steps (GT))", fontsize=11)
    axes[0].axis("off")

    axes[1].imshow(image_explicit)
    axes[1].set_title(f"Explicit Euler \n({num_steps} steps)", fontsize=11)
    axes[1].axis("off")

    axes[2].imshow(image_implicit)
    axes[2].set_title(
        f"Implicit Euler\n({num_steps} steps, ~{fp_iters} NFE/step)", fontsize=11
    )
    axes[2].axis("off")

    axes[3].imshow(image_crank)
    axes[3].set_title(
        f"Crank Nicolson\n({num_steps} steps, ~{fp_iters} NFE/step)", fontsize=11
    )
    axes[3].axis("off")

    exp_id = "steps" + str(num_steps) + "_fpiters" + str(fp_iters) + "_" + fp_solver

    if crank_nicolson:
        exp_id += "crank_" + exp_id

    # traces = [s["abs_trace"][0].detach().cpu().numpy() for s in stats]
    # abs_trace, _ = plot_fp_convergence(
    #     traces,
    #     logs={},
    #     self_iters=fp_iters,
    #     save_path=save_path + f"/{exp_id}",
    # )

    plt.suptitle(f'"{prompt}"', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path + f"/{exp_id}_samples.png", dpi=150, bbox_inches="tight")


def generate_test_dataset(
    prompt,
    method="explicit",
    n_samples=100,
    n_steps=200,
    height=512,
    width=512,
    save_dir="flux_data",
    fp_iters=10,
    fp_solver="broyden",
    tol=1e-6,
    warm_start=True,
    batch_size=25,
    seed0=1,
):
    """Generate a test dataset of samples using the specified method.

    Args:
        prompt: Text prompt for generation
        method: One of "explicit", "implicit", or "crank"
        n_samples: Number of samples to generate
        n_steps: Number of integration steps
        height: Image height
        width: Image width
        save_dir: Directory to save images
        fp_iters: Fixed-point iterations (for implicit/crank methods)
        fp_solver: Solver name (for implicit/crank methods)
        warm_start: Whether to use warm start (for implicit/crank methods)
        batch_size: Number of images to generate per batch
    """
    pipe = get_flux_pipe()

    # Create save directory
    prompt_slug = prompt.replace(" ", "_").replace("/", "_")[:50]
    os.makedirs(save_dir, exist_ok=True)

    method_name = method.lower()
    if method_name == "explicit":
        method_str = f"explicit_{n_steps}_steps"
    elif method_name == "implicit":
        method_str = f"implicit_{n_steps}_steps_{fp_iters}fp_{fp_solver}"
    elif method_name == "crank":
        method_str = f"crank_{n_steps}_steps_{fp_iters}fp_{fp_solver}"
    else:
        raise ValueError(
            f"Unknown method: {method}. Choose from 'explicit', 'implicit', 'crank'"
        )

    # Create configuration-specific subdirectory
    config_dir = os.path.join(save_dir, f"{method_str}_seed0_{seed0}_{prompt_slug}")
    os.makedirs(config_dir, exist_ok=True)

    if not n_samples:
        print(
            "No new samples to generate, set n_samples > 0, if you want to generate samples."
        )
        return config_dir

    # Check for existing samples and find the starting index
    existing_files = [f for f in os.listdir(config_dir) if f.endswith(".png")]
    if existing_files:
        # Extract indices from filenames (format: "{index}.png")
        existing_indices = []
        for f in existing_files:
            try:
                idx = int(os.path.splitext(f)[0])
                existing_indices.append(idx)
            except ValueError:
                continue
        if existing_indices:
            start_idx = max(existing_indices) + 1
            print(
                f"Found {len(existing_indices)} existing samples (max index: {start_idx - 1})"
            )
            print(f"Continuing from index {start_idx}")
        else:
            start_idx = 0
    else:
        start_idx = 0

    print(
        f"Generating {n_samples} samples with method '{method}' ({n_steps} steps) for prompt: '{prompt}'"
    )
    print(f"Using batch size: {batch_size}")
    print(f"Saving to: {config_dir}/")

    # Calculate number of batches
    n_batches = (n_samples + batch_size - 1) // batch_size

    sample_idx = start_idx  # Global index for filenames
    seed = seed0 + start_idx  # Adjust seed to continue from where we left off
    samples_generated = 0  # Track how many new samples we've generated
    for batch_idx in tqdm(range(n_batches), desc=f"Generating {method} batches"):
        # Calculate actual batch size for this batch (last batch may be smaller)
        current_batch_size = min(batch_size, n_samples - samples_generated)
        # seed = seed0  # Base seed for this batch

        if method_name == "explicit":
            images = sample_explicit_euler(
                pipe,
                prompt,
                num_steps=n_steps,
                height=height,
                width=width,
                seed=seed,
                batch_size=current_batch_size,
            )
        elif method_name == "implicit":
            images, _, _ = sample_implicit_euler(
                pipe,
                prompt,
                num_steps=n_steps,
                height=height,
                width=width,
                seed=seed,
                max_fp_iters=fp_iters,
                tol=tol,
                solver_name=fp_solver,
                warm_start=warm_start,
                batch_size=current_batch_size,
            )
        elif method_name == "crank":
            images, _, _ = sample_crank_nicolson(
                pipe,
                prompt,
                num_steps=n_steps,
                height=height,
                width=width,
                seed=seed,
                max_fp_iters=fp_iters,
                tol=tol,
                solver_name=fp_solver,
                warm_start=warm_start,
                batch_size=current_batch_size,
            )

        # Handle single image case (returned as single image, not list)
        if current_batch_size == 1 and not isinstance(images, list):
            images = [images]

        # Save each image in the batch
        for img_idx, image in enumerate(images):
            global_idx = sample_idx + img_idx
            filename = f"{global_idx}.png"
            filepath = os.path.join(config_dir, filename)
            image.save(filepath)

        sample_idx += current_batch_size
        samples_generated += current_batch_size
        seed += current_batch_size  # Increment seed for next batch

    print(f"Dataset saved to {config_dir}/")
    return config_dir


def load_fid_features(
    exp_name,
    save_dir="flux_data",
    device="cuda",
    as_real=True,
):
    """Load images from an experiment directory and compute FID features.

    Args:
        exp_name: Name of the experiment directory
        save_dir: Base directory where experiments are saved
        device: Device to use for computation
        as_real: Whether to load as "real" (True) or "fake" (False) distribution

    Returns:
        Tuple of (fid_object, n_images) with features loaded
    """
    exp_dir = os.path.join(save_dir, exp_name)

    if not os.path.exists(exp_dir):
        raise ValueError(f"Experiment directory not found: {exp_dir}")

    # Initialize FID metric
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)

    # Transform to convert PIL images to tensors
    transform = transforms.Compose(
        [
            transforms.Resize((299, 299)),  # InceptionV3 expects 299x299
            transforms.ToTensor(),
        ]
    )

    # Load and add images
    exp_images = sorted([f for f in os.listdir(exp_dir) if f.endswith(".png")])
    print(f"Loading {len(exp_images)} images from {exp_name}...")

    for img_name in tqdm(
        exp_images, desc=f"Loading {'real' if as_real else 'fake'} images"
    ):
        img_path = os.path.join(exp_dir, img_name)
        img = Image.open(img_path).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device)
        fid.update(img_tensor, real=as_real)

    return fid, len(exp_images)


def compute_fid(
    exp1_name,
    exp2_name,
    save_dir="flux_data",
    device="cuda",
    reference_fid=None,
    reference_n_images=None,
):
    """Compute FID between two experiment directories.

    Args:
        exp1_name: Name of the first experiment directory (e.g., 'explicit_200_steps_seed0_A_guitar')
        exp2_name: Name of the second experiment directory
        save_dir: Base directory where experiments are saved
        device: Device to use for computation
        reference_fid: Optional pre-loaded FID object with reference (real) features.
                       If provided, exp1_name is only used for naming, not loading.
        reference_n_images: Number of images in reference (required if reference_fid is provided)

    Returns:
        FID score between the two sets of images
    """
    exp2_dir = os.path.join(save_dir, exp2_name)

    if not os.path.exists(exp2_dir):
        raise ValueError(f"Experiment directory not found: {exp2_dir}")

    # Transform to convert PIL images to tensors
    transform = transforms.Compose(
        [
            transforms.Resize((299, 299)),  # InceptionV3 expects 299x299
            transforms.ToTensor(),
        ]
    )

    if reference_fid is not None:
        # Use pre-loaded reference features - need to clone the state
        fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
        # Copy the real statistics from the reference
        fid.real_features_sum = reference_fid.real_features_sum.clone()
        fid.real_features_cov_sum = reference_fid.real_features_cov_sum.clone()
        fid.real_features_num_samples = reference_fid.real_features_num_samples.clone()
        n_exp1_images = reference_n_images
    else:
        # Load reference images from disk
        exp1_dir = os.path.join(save_dir, exp1_name)
        if not os.path.exists(exp1_dir):
            raise ValueError(f"Experiment directory not found: {exp1_dir}")

        fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)

        # Load and add images from first experiment (as "real")
        exp1_images = sorted([f for f in os.listdir(exp1_dir) if f.endswith(".png")])
        print(f"Loading {len(exp1_images)} images from {exp1_name}...")

        for img_name in tqdm(exp1_images, desc="Loading exp1 images"):
            img_path = os.path.join(exp1_dir, img_name)
            img = Image.open(img_path).convert("RGB")
            img_tensor = transform(img).unsqueeze(0).to(device)
            fid.update(img_tensor, real=True)

        n_exp1_images = len(exp1_images)

    # Load and add images from second experiment (as "fake")
    exp2_images = sorted([f for f in os.listdir(exp2_dir) if f.endswith(".png")])
    print(f"Loading {len(exp2_images)} images from {exp2_name}...")

    for img_name in tqdm(exp2_images, desc="Loading exp2 images"):
        img_path = os.path.join(exp2_dir, img_name)
        img = Image.open(img_path).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device)
        fid.update(img_tensor, real=False)

    # Compute FID
    fid_score = fid.compute().item()
    print(f"\nFID between '{exp1_name}' and '{exp2_name}': {fid_score:.4f}")

    # Save FID result to JSON file
    fid_results_path = os.path.join(save_dir, "fid_results.json")

    # Load existing results or create new dict
    if os.path.exists(fid_results_path):
        with open(fid_results_path, "r") as f:
            fid_results = json.load(f)
    else:
        fid_results = {}

    # Create a unique key for this comparison
    comparison_key = f"{exp1_name}_vs_{exp2_name}"

    # Add the new result
    fid_results[comparison_key] = {
        "exp1": exp1_name,
        "exp2": exp2_name,
        "fid_score": fid_score,
        "n_images_exp1": n_exp1_images,
        "n_images_exp2": len(exp2_images),
    }

    # Save updated results atomically (write to temp file, then rename)
    fid_results_tmp_path = fid_results_path + ".tmp"
    with open(fid_results_tmp_path, "w") as f:
        json.dump(fid_results, f, indent=2)
    os.replace(fid_results_tmp_path, fid_results_path)  # Atomic rename

    print(f"FID result saved to {fid_results_path}")

    return fid_score


def plot_fid_comparison(
    crank_steps=None,
    implicit_steps=None,
    explicit_steps=None,
    baseline_steps=100,
    fp_iters=10,
    fp_solver="broyden",
    prompt="A guitar",
    res=128,
    save_dir="blob/flux",
    seed0=5000,
):
    """Plot FID comparison between different methods and step counts.

    Args:
        crank_steps: List of step counts for Crank-Nicolson method
        implicit_steps: List of step counts for Implicit Euler method
        explicit_steps: List of step counts for Explicit Euler method
        fp_iters: Fixed-point iterations used for implicit methods
        fp_solver: Fixed-point solver used
        prompt: Text prompt used for generation
        res: Image resolution
        save_dir: Base directory where experiments are saved
        seed0: Base seed used for experiments
    """
    if crank_steps is None:
        crank_steps = []
    if implicit_steps is None:
        implicit_steps = []
    if explicit_steps is None:
        explicit_steps = []

    prompt_slug = prompt.replace(" ", "_").replace("/", "_")[:50]
    data_dir = os.path.join(save_dir, f"flux_data_{res}")
    fid_results_path = os.path.join(data_dir, "fid_results.json")

    # Reference experiment name
    reference_exp_name = f"explicit_{baseline_steps}_steps_seed0_0_{prompt_slug}"
    reference_path = os.path.join(data_dir, reference_exp_name)

    if not os.path.exists(reference_path):
        raise ValueError(f"Reference dataset not found at {reference_path}")

    # Load existing FID results
    if os.path.exists(fid_results_path):
        with open(fid_results_path, "r") as f:
            fid_results = json.load(f)
    else:
        fid_results = {}

    # Collect FID scores for each method
    results = {
        "explicit": {"steps": [], "fids": []},
        "implicit": {"steps": [], "fids": []},
        "crank": {"steps": [], "fids": []},
    }

    def preload_reference_features():
        """Pre-load reference features for FID computation."""
        print(f"Pre-loading reference dataset: {reference_exp_name}")
        ref_fid, ref_n_images = load_fid_features(
            exp_name=reference_exp_name,
            save_dir=data_dir,
            as_real=True,
        )
        return ref_fid, ref_n_images

    reference_fid, reference_n_images = None, None

    # Process explicit steps
    for n_steps in explicit_steps:
        exp_name = f"explicit_{n_steps}_steps_seed0_{seed0}_{prompt_slug}"
        comparison_key = f"{reference_exp_name}_vs_{exp_name}"

        if comparison_key in fid_results:
            fid_score = fid_results[comparison_key]["fid_score"]
            print(f"Found existing FID for {exp_name}: {fid_score:.4f}")
        else:
            exp_path = os.path.join(data_dir, exp_name)
            if os.path.exists(exp_path):
                print(f"Computing FID for {exp_name}...")

                if reference_fid is None:
                    reference_fid, reference_n_images = preload_reference_features()

                fid_score = compute_fid(
                    exp1_name=reference_exp_name,
                    exp2_name=exp_name,
                    save_dir=data_dir,
                    reference_fid=reference_fid,
                    reference_n_images=reference_n_images,
                )
            else:
                print(f"Warning: Experiment {exp_name} not found, skipping.")
                continue

        results["explicit"]["steps"].append(n_steps)
        results["explicit"]["fids"].append(fid_score)

    # Process implicit steps
    for n_steps in implicit_steps:
        exp_name = f"implicit_{n_steps}_steps_{fp_iters}fp_{fp_solver}_seed0_{seed0}_{prompt_slug}"
        comparison_key = f"{reference_exp_name}_vs_{exp_name}"

        if comparison_key in fid_results:
            fid_score = fid_results[comparison_key]["fid_score"]
            print(f"Found existing FID for {exp_name}: {fid_score:.4f}")
        else:
            exp_path = os.path.join(data_dir, exp_name)
            if os.path.exists(exp_path):
                print(f"Computing FID for {exp_name}...")

                if reference_fid is None:
                    # if not cached, preload now
                    reference_fid, reference_n_images = preload_reference_features()

                fid_score = compute_fid(
                    exp1_name=reference_exp_name,
                    exp2_name=exp_name,
                    save_dir=data_dir,
                    reference_fid=reference_fid,
                    reference_n_images=reference_n_images,
                )
            else:
                print(f"Warning: Experiment {exp_name} not found, skipping.")
                continue

        results["implicit"]["steps"].append(n_steps)
        results["implicit"]["fids"].append(fid_score)

    # Process crank steps
    for n_steps in crank_steps:
        exp_name = f"crank_{n_steps}_steps_{fp_iters}fp_{fp_solver}_seed0_{seed0}_{prompt_slug}"
        comparison_key = f"{reference_exp_name}_vs_{exp_name}"

        if comparison_key in fid_results:
            fid_score = fid_results[comparison_key]["fid_score"]
            print(f"Found existing FID for {exp_name}: {fid_score:.4f}")
        else:
            exp_path = os.path.join(data_dir, exp_name)
            if os.path.exists(exp_path):
                print(f"Computing FID for {exp_name}...")

                if reference_fid is None:
                    # if not cached, preload now
                    reference_fid, reference_n_images = preload_reference_features()

                fid_score = compute_fid(
                    exp1_name=reference_exp_name,
                    exp2_name=exp_name,
                    save_dir=data_dir,
                    reference_fid=reference_fid,
                    reference_n_images=reference_n_images,
                )
            else:
                print(f"Warning: Experiment {exp_name} not found, skipping.")
                continue

        results["crank"]["steps"].append(n_steps)
        results["crank"]["fids"].append(fid_score)

    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 6))

    markers = {"explicit": "o", "implicit": "s", "crank": "^"}
    colors = {"explicit": "blue", "implicit": "orange", "crank": "green"}
    labels = {
        "explicit": "Explicit Euler",
        "implicit": f"Implicit Euler ({fp_iters} FP iters)",
        "crank": f"Crank-Nicolson ({fp_iters} FP iters)",
    }

    for method in ["explicit", "implicit", "crank"]:
        if results[method]["steps"]:
            ax.plot(
                results[method]["steps"],
                results[method]["fids"],
                marker=markers[method],
                color=colors[method],
                label=labels[method],
                linewidth=2,
                markersize=8,
            )

    ax.set_xlabel("Number of Steps", fontsize=12)
    ax.set_ylabel("FID (vs Explicit 200 steps)", fontsize=12)
    ax.set_title(f'FID Comparison for "{prompt}" (res={res})', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xscale("log", base=2)

    # Save the plot
    plot_path = os.path.join(data_dir, f"fid_comparison_{prompt_slug}.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {plot_path}")

    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Generate FLUX samples with various integration methods"
    )
    parser.add_argument(
        "--method",
        type=str,
        default="explicit",
        choices=["explicit", "implicit", "crank"],
        help="Integration method to use",
    )
    parser.add_argument(
        "--n_samples", type=int, default=None, help="Number of samples to generate"
    )
    parser.add_argument(
        "--prompt", type=str, default="A guitar", help="Text prompt for generation"
    )
    parser.add_argument(
        "--n_steps", type=int, default=200, help="Number of integration steps"
    )
    parser.add_argument(
        "--fp_iters",
        type=int,
        default=10,
        help="Fixed-point iterations (for implicit/crank)",
    )
    parser.add_argument(
        "--seed", type=int, default=5000, help="Base seed for generation"
    )
    parser.add_argument(
        "--batch_size", type=int, default=128, help="Batch size for generation"
    )
    parser.add_argument(
        "--res", type=int, default=128, help="Image resolution (height and width)"
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="blob/flux",
        help="Directory to save images (default: blob/flux)",
    )
    parser.add_argument(
        "--fp_solver",
        type=str,
        default="broyden",
        help="Fixed-point solver (for implicit/crank)",
    )
    parser.add_argument(
        "--cold_start",
        action="store_true",
        default=False,
        help="Use cold start (for implicit/crank)",
    )
    parser.add_argument(
        "--hf_token",
        type=str,
        default=None,
        help="HuggingFace token for accessing gated models (can also use HF_TOKEN env var)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        default=False,
        help="Plot FID comparison after generation",
    )

    args = parser.parse_args()

    # Handle HuggingFace authentication
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")
    if hf_token:
        hf_login(token=hf_token)
        print("Logged in to HuggingFace")
    else:
        print(
            "Warning: No HF_TOKEN provided. If using a gated model, set --hf_token or HF_TOKEN env var."
        )

    # Set default save_dir based on resolution if not provided
    save_dir = args.save_dir if args.save_dir else f"blob/flux"

    save_dir = os.path.join(save_dir, "flux_data_" + str(args.res))
    # Generate test dataset
    config_dir = generate_test_dataset(
        prompt=args.prompt,
        method=args.method,
        n_samples=args.n_samples,
        n_steps=args.n_steps,
        height=args.res,
        width=args.res,
        save_dir=save_dir,
        fp_iters=args.fp_iters,
        fp_solver=args.fp_solver,
        warm_start=not args.cold_start,
        batch_size=args.batch_size,
        seed0=args.seed,
    )

    if not args.plot:
        # Compute FID between new dataset and reference (explicit 200 steps seed0 0)
        prompt_slug = args.prompt.replace(" ", "_").replace("/", "_")[:50]

        # Get generated experiment name from config_dir
        generated_exp_name = os.path.basename(config_dir)
        reference_exp_name = os.path.join(f"explicit_200_steps_seed0_0_{prompt_slug}")
        # Only compute FID if the reference dataset exists and it's different from the generated one
        if os.path.exists(os.path.join(save_dir, reference_exp_name)):
            fid_score = compute_fid(
                exp1_name=reference_exp_name,
                exp2_name=generated_exp_name,
                save_dir=save_dir,
            )
            print(f"FID between generated dataset and reference: {fid_score:.4f}")
        else:
            print(
                f"Reference dataset not found at {reference_exp_name}, skipping FID calculation."
            )

    if args.plot:
        plot_fid_comparison(
            crank_steps=[2, 4, 8, 16],  # [2, 3, 4, 5, 6, 7, 8, 9, 10],
            implicit_steps=[],  # [2, 4, 8],
            explicit_steps=[2, 4, 8, 16],  # [2, 3, 4, 5, 6, 7, 8, 9, 10],
            fp_iters=args.fp_iters,
            fp_solver=args.fp_solver,
            prompt=args.prompt,
            res=args.res,
            save_dir=args.save_dir,
            seed0=args.seed,
        )
