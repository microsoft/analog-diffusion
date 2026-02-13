import yaml
import torch
import os
import wandb
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


def compute_metrics(gt, recon, fid_obj, lpips_obj):
    """
    SSIM, PSNR: higher is better, in [TODO, TODO]
    FID, LPIPS: lower is better, in [TODO, TODO]
    """
    gt_numpy, recon_numpy = gt.cpu().numpy(), recon.cpu().numpy()
    ssim_list = ssim_score(gt_numpy, recon_numpy)
    psnr_list = psnr_score(gt_numpy, recon_numpy)
    mse_list = mse_score(gt_numpy, recon_numpy)
    fid_obj = update_FID_score_object(gt, recon, fid_obj)
    lpips_obj = update_LPIPS_score_object(gt, recon, lpips_obj)

    metrics = {
        "ssim": ssim_list,
        "psnr": psnr_list,
        "mse": mse_list,
    }
    return metrics, fid_obj, lpips_obj


def ssim_score(gt, recon):
    # data_range is "difference between maximum and minimum possible values"
    ssim_list = []
    for img_gt, img_recon in zip(gt, recon):
        img_ssim = ssim(img_gt, img_recon, data_range=1 - (-1), channel_axis=-3)
        ssim_list.append(img_ssim)
    return ssim_list


def psnr_score(gt, recon):
    # data_range is "distance between minimum and maximum possible values"
    psnr_list = []
    for img_gt, img_recon in zip(gt, recon):
        img_psnr = psnr(img_gt, img_recon, data_range=1 - (-1))
        psnr_list.append(img_psnr)
    return psnr_list


def mse_score(gt, recon):
    mse_list = []
    for img_gt, img_recon in zip(gt, recon):
        img_mse = np.mean((img_gt - img_recon) ** 2)
        mse_list.append(img_mse)
    return mse_list


# TODO which features are commonly used in the literature?
def get_FID_score_object(input_img_size, features=2048, normalize=True, device="cuda"):
    """
    normalize=True expects image to be float in [0,1].
    """
    return FrechetInceptionDistance(
        feature=features, normalize=normalize, input_img_size=input_img_size
    ).to(device)


def update_FID_score_object(gt, recon, fid_obj):
    # assumes gt and recon are arrays [B,3,H,W] and are [0,1].
    # gt and recon are in [-1,1] -> make in [0,1]
    gt = (gt + 1) / 2
    recon = (recon + 1) / 2
    if len(gt.shape) == 3:
        # insert batch dimension
        gt = gt.unsqueeze(0)
    if len(recon.shape) == 3:
        # insert batch dimension
        recon = recon.unsqueeze(0)
    fid_obj.update(gt, real=True)
    fid_obj.update(recon, real=False)
    return fid_obj


def get_LPIPS_score_object(net_type="alex", device="cuda"):
    # normalize=False expects input in [-1,1] according to docstring
    return LearnedPerceptualImagePatchSimilarity(net_type=net_type, normalize=False).to(
        device
    )


def update_LPIPS_score_object(gt, recon, lpips_obj):
    # assumes gt and recon are arrays [B,3,H,W] and are [-1,1]
    if len(gt.shape) == 3:
        # insert batch dimension
        gt = gt.unsqueeze(0)
    if len(recon.shape) == 3:
        # insert batch dimension
        recon = recon.unsqueeze(0)
    lpips_obj.update(gt, recon)
    return lpips_obj


def compute_sample_metrics(
    dataloader, pipeline, n_samples, num_inf_timesteps, batch_size, seed, device
):
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    # TODO fix Inception score implementation using https://pytorch.org/ignite/generated/ignite.metrics.InceptionScore.html#ignite.metrics.InceptionScore.update
    n_batches = n_samples // batch_size

    # generated (fake) images
    for i in range(n_batches):
        images = pipeline(
            batch_size=batch_size,
            num_inference_steps=num_inf_timesteps,
            generator=torch.manual_seed(seed),
            output_type="torch.tensor",
        ).images
        # images are in [0, 1]
        images = images.permute(0, 3, 1, 2)  # channels as 1st dim
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)  # FID requires 3 channels
        images = images.to(device=pipeline.device)
        fid.update(images, real=False)

    # images from training data (real)
    for i, batch in enumerate(dataloader):
        images = batch["image"]
        # convert [-1, 1] to [0, 1]
        images = (images + 1) / 2
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)  # FID requires 3 channels
        images = images.to(device=pipeline.device)
        fid.update(images, real=True)
        if i == n_batches - 1:
            break
    fid_score = fid.compute().item()
    return {"eval/fid": fid_score}
