import hydra
from omegaconf import DictConfig, OmegaConf
import wandb
import math
import torch.profiler

from adm.utils.latent_utils.vae import get_vae_model, save_config_yaml
from adm.utils.latent_utils.vae_trainer import VAETrainer
from adm.utils.data_utils.get_dataset import get_dataset
from adm.utils.train_utils.run_utils import make_deterministic


@hydra.main(
    version_base=None, config_path="../../../configs/adm_aoc", config_name="train_vae")
def main(config: DictConfig) -> None:

    make_deterministic(config.seed)

    wandb.init(
        entity=config.wandb.entity,
        project=config.wandb.project,
        id=config.wandb.id,
        mode=config.wandb.mode,
        resume="allow",
    )
    wandb.config.update(OmegaConf.to_container(config))

    train_dataset, data_shape = get_dataset(**config.data, train=True)
    # move the entire dataset to the GPU (this only works for the kind of small datasets we use)
    if config.data.dataset_name not in ["mnist", "fashion_mnist", "svhn", "emnist"]:
        train_dataset = train_dataset.to("cuda")

    vae = get_vae_model(
        model_name=config.model.name, config=config, data_shape=data_shape
    )
    save_config_yaml(config=config)

    num_params = sum(p.numel() for p in vae.parameters())
    print(f"VAE has {num_params} parameters.")

    vae_trainer = VAETrainer(
        model=vae,
        train_dataset=train_dataset,
        data_shape=data_shape,
        **config.trainer,
    )
    print("Training the VAE...")
    vae_trainer.train()
    print("VAE training complete.")


if __name__ == "__main__":
    main()
