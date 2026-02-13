from diffusers import DDIMScheduler, DDPMScheduler


class DDIM(DDIMScheduler):
    """
    Wrapper around huggingface diffusers DDIM to add method `add_noise_and_get_target`.
    """

    def add_noise_and_get_target(self, clean_samples, noise, timesteps):
        """
        Adapts the standard `add_noise` method to output the prediction target for the AOC scheduler, which absorbs some terms.
        """
        noisy_samples = self.add_noise(clean_samples, noise, timesteps)
        target = noise
        return noisy_samples, target


class DDPM(DDPMScheduler):
    """
    Wrapper around huggingface diffusers DDPM to add method `add_noise_and_get_target`.
    """

    def add_noise_and_get_target(self, clean_samples, noise, timesteps):
        """
        Adapts the standard `add_noise` method to output the prediction target for the AOC scheduler, which absorbs some terms.
        """
        noisy_samples = self.add_noise(clean_samples, noise, timesteps)
        target = noise
        return noisy_samples, target
