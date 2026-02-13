import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL
from tqdm import tqdm
import numpy as np
from typing import Optional, Union

from torchdeq.solver import get_solver


# =============================================================================
# Flow Matching
# =============================================================================


class LatentFlowMatching:
    """
    Latent Flow Matching training and sampling.

    Uses a pretrained VAE to encode images to latent space,
    then performs flow matching in that latent space.

    Uses the optimal transport conditional flow:
        z_t = (1 - t) * z_0 + t * z_1

    where z_0 ~ N(0, I) is noise and z_1 is encoded data.
    """

    def __init__(
        self,
        model: nn.Module,
        vae: AutoencoderKL,
        vae_scale_factor: float = 0.18215,
        timestep_sampling: str = "uniform",
    ):
        self.model = model
        self.vae = vae
        self.vae_scale_factor = vae_scale_factor
        self.timestep_sampling = timestep_sampling

    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample timesteps according to configured strategy."""
        if self.timestep_sampling == "logit_normal":
            # Logit-normal sampling (as in SD3): biases towards middle of [0, 1]
            return torch.sigmoid(torch.randn(batch_size, device=device))
        else:
            # Uniform sampling
            return torch.rand(batch_size, device=device)

    @staticmethod
    def get_velocity_adaptive_schedule(
        num_steps: int,
        velocity_profile: Optional[Union[list, np.ndarray]] = None,
        device: torch.device = torch.device("cpu"),
    ) -> torch.Tensor:
        """
        Compute timestep schedule that accounts for varying velocity magnitude.
        
        This performs arc-length parameterization: steps are placed so that
        each step covers approximately equal "distance" along the ODE trajectory,
        rather than equal time intervals.
        
        Use this to reduce the contrast difference between explicit and implicit
        Euler when the velocity field has time-varying magnitude.
        
        Args:
            num_steps: Number of integration steps
            velocity_profile: Velocity magnitude at uniform timesteps (e.g., from 
                              LipschitzResults.velocity_magnitude). If None, returns
                              uniform schedule.
            device: Device to place the schedule on
        
        Returns:
            Tensor of shape (num_steps + 1,) with timesteps in [0, 1]
        """
        if velocity_profile is None:
            return torch.linspace(0, 1, num_steps + 1, device=device)
        
        vel_profile = np.array(velocity_profile)
        t_uniform = np.linspace(0, 1, len(vel_profile))
        
        # Compute CDF of velocity magnitude (arc-length parameterization)
        # Add small epsilon to avoid division by zero
        cumsum = np.cumsum(vel_profile + 1e-8)
        cdf = cumsum / cumsum[-1]
        
        # Invert: uniform s -> non-uniform t
        # More steps where velocity is high, fewer where it's low
        s_uniform = np.linspace(0, 1, num_steps + 1)
        t_schedule = np.interp(s_uniform, cdf, t_uniform)
        
        # Ensure exact boundaries
        t_schedule[0] = 0.0
        t_schedule[-1] = 1.0
        
        return torch.from_numpy(t_schedule).float().to(device)

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images to latent space using the VAE."""
        latent_dist = self.vae.encode(images).latent_dist
        latents = latent_dist.sample() * self.vae_scale_factor
        return latents

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents back to image space using the VAE."""
        latents = latents / self.vae_scale_factor
        images = self.vae.decode(latents).sample
        return images

    def compute_loss(self, images: torch.Tensor) -> torch.Tensor:
        """
        Compute flow matching loss in latent space.

        Args:
            images: Image samples (B, 3, H, W) in [-1, 1]

        Returns:
            Scalar loss value
        """
        # Encode images to latent space
        with torch.no_grad():
            z_1 = self.encode(images)

        batch_size = z_1.shape[0]
        device = z_1.device

        # Sample noise (source distribution) in latent space
        z_0 = torch.randn_like(z_1)

        # Sample timesteps according to configured strategy
        t = self.sample_timesteps(batch_size, device)

        # Interpolate between noise and latent (optimal transport path)
        t_expanded = t[:, None, None, None]
        z_t = (1 - t_expanded) * z_0 + t_expanded * z_1

        # Target velocity (conditional vector field)
        target_velocity = z_1 - z_0

        # Predict velocity (timesteps in [0, 1000])
        timesteps = t * 1000
        pred_velocity = self.model(z_t, timesteps).sample

        # MSE loss
        loss = F.mse_loss(pred_velocity, target_velocity)

        return loss

    def compute_loss_from_latents(self, z_1: torch.Tensor) -> torch.Tensor:
        """
        Compute flow matching loss from pre-encoded latents.
        Faster than compute_loss() since it skips VAE encoding.

        Args:
            z_1: Pre-encoded latent samples (B, 4, H, W)

        Returns:
            Scalar loss value
        """
        batch_size = z_1.shape[0]
        device = z_1.device

        # Sample noise (source distribution) in latent space
        z_0 = torch.randn_like(z_1)

        # Sample timesteps according to configured strategy
        t = self.sample_timesteps(batch_size, device)

        # Interpolate between noise and latent (optimal transport path)
        t_expanded = t[:, None, None, None]
        z_t = (1 - t_expanded) * z_0 + t_expanded * z_1

        # Target velocity (conditional vector field)
        target_velocity = z_1 - z_0

        # Predict velocity
        timesteps = t * 1000
        pred_velocity = self.model(z_t, timesteps).sample

        # MSE loss
        loss = F.mse_loss(pred_velocity, target_velocity)

        return loss

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        latent_shape: "tuple[int, int, int]",
        num_steps: int = 50,
        device: torch.device = torch.device("cuda"),
        return_latents: bool = False,
        timestep_schedule: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate samples using Euler integration in latent space.

        Args:
            batch_size: Number of samples to generate
            latent_shape: (C, H, W) shape of latents (typically (4, H/8, W/8))
            num_steps: Number of integration steps
            device: Device to generate on
            return_latents: If True, return latents instead of decoded images
            timestep_schedule: Optional tensor of shape (num_steps + 1,) with
                               timesteps in [0, 1]. Use get_velocity_adaptive_schedule()
                               to generate. If None, uses uniform timesteps.

        Returns:
            Generated images (B, 3, H, W) or latents if return_latents=True
        """
        self.model.eval()

        # Start from noise in latent space
        z = torch.randn(batch_size, *latent_shape, device=device)

        # Get timestep schedule
        if timestep_schedule is None:
            timestep_schedule = torch.linspace(0, 1, num_steps + 1, device=device)
        else:
            timestep_schedule = timestep_schedule.to(device)

        # Euler integration
        for i in tqdm(range(num_steps), desc="Euler", leave=False):
            t_curr = timestep_schedule[i]
            t_next = timestep_schedule[i + 1]
            dt = t_next - t_curr
            
            t = torch.ones(batch_size, device=device) * t_curr
            timesteps = t * 1000

            # Predict velocity
            v = self.model(z, timesteps).sample

            # Euler step
            z = z + v * dt

        if return_latents:
            return z

        # Decode to image space
        images = self.decode(z)
        return images

    @torch.no_grad()
    def sample_midpoint(
        self,
        batch_size: int,
        latent_shape: "tuple[int, int, int]",
        num_steps: int = 50,
        device: torch.device = torch.device("cuda"),
        return_latents: bool = False,
        timestep_schedule: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate samples using midpoint method (2nd order) in latent space.
        """
        self.model.eval()

        z = torch.randn(batch_size, *latent_shape, device=device)
        
        # Get timestep schedule
        if timestep_schedule is None:
            timestep_schedule = torch.linspace(0, 1, num_steps + 1, device=device)
        else:
            timestep_schedule = timestep_schedule.to(device)

        for i in tqdm(range(num_steps), desc="Midpoint", leave=False):
            t_curr = timestep_schedule[i]
            t_next = timestep_schedule[i + 1]
            t_mid_val = (t_curr + t_next) / 2
            dt = t_next - t_curr
            
            t = torch.ones(batch_size, device=device) * t_curr
            t_mid = torch.ones(batch_size, device=device) * t_mid_val

            v = self.model(z, t * 1000).sample
            z_mid = z + v * (dt / 2)
            v_mid = self.model(z_mid, t_mid * 1000).sample
            z = z + v_mid * dt

        if return_latents:
            return z

        # Decode to image space
        images = self.decode(z)
        return images

    def sample_heun(
        self,
        batch_size: int,
        latent_shape: "tuple[int, int, int]",
        num_steps: int = 50,
        device: torch.device = torch.device("cuda"),
        return_latents: bool = False,
        timestep_schedule: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate samples using Heun's method (improved Euler) in latent space.
        """
        self.model.eval()

        z = torch.randn(batch_size, *latent_shape, device=device)
        
        # Get timestep schedule
        if timestep_schedule is None:
            timestep_schedule = torch.linspace(0, 1, num_steps + 1, device=device)
        else:
            timestep_schedule = timestep_schedule.to(device)

        for i in tqdm(range(num_steps), desc="Heun", leave=False):
            t_curr = timestep_schedule[i]
            t_next_val = timestep_schedule[i + 1]
            dt = t_next_val - t_curr
            
            t = torch.ones(batch_size, device=device) * t_curr
            t_next = torch.ones(batch_size, device=device) * t_next_val

            v = self.model(z, t * 1000).sample
            z_euler = z + v * dt
            v_next = self.model(z_euler, t_next * 1000).sample
            z = z + (v + v_next) * (dt / 2)

        if return_latents:
            return z

        # Decode to image space
        images = self.decode(z)
        return images

    @torch.no_grad()
    def sample_implicit_euler(
        self,
        batch_size: int,
        latent_shape: "tuple[int, int, int]",
        num_steps: int = 50,
        device: torch.device = torch.device("cuda"),
        return_latents: bool = False,
        max_iters: int = 5,
        tol: float = 1e-5,
        solver: str = "fixed_point_iter",
        warm_start: bool = True,
        timestep_schedule: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate samples using implicit Euler method in latent space.

        Solves: z_{n+1} = z_n + dt * v(z_{n+1}, t_{n+1})
        using fixed-point iteration.

        Args:
            batch_size: Number of samples to generate
            latent_shape: (C, H, W) shape of latents
            num_steps: Number of integration steps
            device: Device to generate on
            return_latents: If True, return latents instead of decoded images
            max_iters: Maximum fixed-point iterations per step
            tol: Convergence tolerance for fixed-point iteration
            timestep_schedule: Optional tensor of shape (num_steps + 1,) with
                               timesteps in [0, 1]. Use get_velocity_adaptive_schedule()
                               to generate. If None, uses uniform timesteps.

        Returns:
            Generated images (B, 3, H, W) or latents if return_latents=True
        """

        solver = get_solver(solver)
        self.model.eval()

        z = torch.randn(batch_size, *latent_shape, device=device)
        
        # Get timestep schedule
        if timestep_schedule is None:
            timestep_schedule = torch.linspace(0, 1, num_steps + 1, device=device)
        else:
            timestep_schedule = timestep_schedule.to(device)

        solver_stats = []
        traces = []
        for i in tqdm(range(num_steps), desc="Implicit Euler", leave=False):
            t_curr = timestep_schedule[i]
            t_next_val = timestep_schedule[i + 1]
            dt = t_next_val - t_curr
            
            t_next = torch.ones(batch_size, device=device) * t_next_val

            if warm_start:
                # Initial guess using explicit Euler
                t_curr_batch = torch.ones(batch_size, device=device) * t_curr
                v_curr = self.model(z, t_curr_batch * 1000).sample
                z_next = z + v_curr * dt

                # Warm start counts as the first iteration (this way true and false is the same for fixed_point_iter)
                # max_iters = max_iters - 1
                # assert max_iters >= 0, "max_iters must be at least 1 when warm_start is True"
            else:
                z_next = z.clone()

            def fixed_point_iter(z_next):
                v_next = self.model(z_next, t_next * 1000).sample
                traces.append(torch.max(torch.abs(z_next - z_next.clone())).item())
                return z + v_next * dt

            z_next, _, stats = solver(
                fixed_point_iter, z_next, tol=tol, max_iter=max_iters
            )
            solver_stats.append(stats)

            z = z_next

        if return_latents:
            return z

        # Decode to image space
        images = self.decode(z)
        return images

    @torch.no_grad()
    def sample_crank_nicolson(
        self,
        batch_size: int,
        latent_shape: "tuple[int, int, int]",
        num_steps: int = 50,
        device: torch.device = torch.device("cuda"),
        return_latents: bool = False,
        max_iters: int = 5,
        tol: float = 1e-5,
        solver: str = "fixed_point_iter",
        timestep_schedule: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate samples using Crank-Nicolson method in latent space.

        Solves: z_{n+1} = z_n + (dt/2) * [v(z_n, t_n) + v(z_{n+1}, t_{n+1})]
        using fixed-point iteration.

        Args:
            batch_size: Number of samples to generate
            latent_shape: (C, H, W) shape of latents
            num_steps: Number of integration steps
            device: Device to generate on
            return_latents: If True, return latents instead of decoded images
            max_iters: Maximum fixed-point iterations per step
            tol: Convergence tolerance for fixed-point iteration
            solver: Solver type for fixed-point iteration
            timestep_schedule: Optional tensor of shape (num_steps + 1,) with
                               timesteps in [0, 1]. Use get_velocity_adaptive_schedule()
                               to generate. If None, uses uniform timesteps.

        Returns:
            Generated images (B, 3, H, W) or latents if return_latents=True
        """
        solver = get_solver(solver)
        self.model.eval()

        z = torch.randn(batch_size, *latent_shape, device=device)
        
        # Get timestep schedule
        if timestep_schedule is None:
            timestep_schedule = torch.linspace(0, 1, num_steps + 1, device=device)
        else:
            timestep_schedule = timestep_schedule.to(device)

        solver_stats = []
        for i in tqdm(range(num_steps), desc="Crank-Nicolson", leave=False):
            t_curr_val = timestep_schedule[i]
            t_next_val = timestep_schedule[i + 1]
            dt = t_next_val - t_curr_val
            
            t_curr = torch.ones(batch_size, device=device) * t_curr_val
            t_next = torch.ones(batch_size, device=device) * t_next_val

            # Velocity at current point
            v_curr = self.model(z, t_curr * 1000).sample

            # Initial guess using explicit Euler (warm start comes for free)
            z_init = z + v_curr * dt

            def fixed_point_iter(z_next):
                v_next = self.model(z_next, t_next * 1000).sample
                return z + (v_curr + v_next) * (dt / 2)

            z_next, _, stats = solver(
                fixed_point_iter, z_init, tol=tol, max_iter=max_iters
            )
            solver_stats.append(stats)

            z = z_next

        if return_latents:
            return z

        # Decode to image space
        images = self.decode(z)
        return images
