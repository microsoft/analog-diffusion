# Analog Diffusion Models (ADM)
<p align="center">
  <img src="img/multi_experiment_sample_grid.jpg" alt="ADMs at scale" width="1000">
</p>

This repository contains code to reproduce and expand on the results presented in our paper.
There are two independent subrepos:
- `adm_lean`: A minimalistic implementation of ADMs to help understand the method as well as to reproduce and build on our large scale experiments
- `adm`: A more comprehensive codebase containing all experiments (hardware, latent + hardware & large scale) using wandb, hydra, `diffusers`-style diffusion schedulers/pipelines

## Dependencies
The dependencies are listed in requirements.txt, create a virtual environment and install them via
```bash
pip install -r requirements.txt
```

## Dataset preparation
To reproduce our results for the Butterflies, Oxford Flowers and AFHQ_v2 datasets, download, split and pre-encode the respective datasets via
```bash
python prepare_dataset.py --name afhq  --data_dir ./blob/datasets --encode_latents
```
All other datasets are downloaded or generated on the fly.

## ADM_LEAN
This subrepo contains the code to reproduce our results in Figure 4.
### Training
Our exact results can be reproduced via
```bash
python adm_lean/train.py --dataset afhq --data_root ./blob/datasets/afhq --architecture dit-s/2 --augment_flips --checkpoint_dir ./blob/models/afhq_dit
python adm_lean/train.py --dataset flowers --data_root ./blob/datsets/flowers --architecture unet --checkpoint_dir ./blob/models/flowers_unet
python adm_lean/train.py --dataset butterflies --data_root ./blob/datasets/butterflies --architecture mixer-l/4 --augment_flips --checkpoint_dir ./blob/models/butterflies_dt
```

### Evaluation
```bash
python adm_lean/eval.py --checkpoint ./blob/models/afhq_dit/final_model_ema.pt
python adm_lean/eval.py --checkpoint ./blob/models/flowers_unet/final_model_ema.pt
python adm_lean/eval.py --checkpoint ./blob/models/butterflies_dt/final_model_ema.pt
```

### Flux experiments
The experiments using the text-to-image diffusion model FLUX.1 can be reproduced by running e.g.
```bash
python adm_lean/flux.py --res 512 --n_steps 2 --method explicit --prompt "a library" 
```

### Plotting
All plots contained in Figure 4 (and related figures) are contained in `adm_lean/plots.ipynb`.
Modify the first cell with the respective checkpoint paths of your trained models.


## ADM (full)
<p align="center">
  <img src="img/aoc_modular.png" alt="AOC Modular" height="250">
  <img src="img/adm_process.jpg" alt="ADM Process" height="250">
</p>

### AOC models
To use the full `adm` repo first set up a weights and biases (wandb) entity `ENTITY`.
You can update `./configs/adm_aoc/wandb/wandb.yaml` with your entity and project name or override the defaults by passing them to `run_adm_aoc.py` via hydra, i.e., `wandb.entity=ENTITY`.
Models to run on the AOC hardware can be trained using the digital twin via
```bash
python run_adm_aoc.py -cn aoc_dt data=moons model_save_dir=null
```
Specify `model_save_dir` to save the model locally, otherwise it gets uploaded to wandb (small models only).

Models can be post-processed, evaluated and exported to be run on the AOC hardware as follows.
Find the respective run on wandb and copy its `run_id` contained in the `Run path = ENTITY/PROJECT/RUN_ID`.
```bash
python run_adm_aoc.py wandb.id=RUN_ID
```
This load the latest checkpoint (earlier checkpoints can be loaded by adding e.g. `wandb.restore_step=5000`), restores the configuration and runs all evaluations and export functions.
The original run configuration can be overriden at this stage by using e.g. `+scheduler.num_inference_steps=50`. Note that hydras `+arg` syntax is required as `config/adm_aoc/eval.yaml` does not contain any of the train config keys.
Check `configs/adm_aoc` for possible training/eval specifications.

### Latent AOC models
First train a VAE using, e.g.,
```bash
python -m adm.utils.latent_utils.train_vae data.dataset_name=fashion_mnist
```
Then extract the run_id `VAE_RUN_ID` from the corresponding wandb run.
Training the latent ADM can then be done via
```bash
python run_adm_aoc.py -cn latent_adm_dt model.vae_model.run_id=VAE_RUN_ID
```


### ADM models (no AOC)
Training and evaluation of non-AOC models follows the same syntax but using instead
```bash
python run_adm.py -cn adm model_save_dir=./blob/models
``` 
As generally these models are large, it is necessary to specify a local `model_save_dir` to avoid the model getting uploaded to wandb.
Check `configs/adm` for possible training/eval specifications.
