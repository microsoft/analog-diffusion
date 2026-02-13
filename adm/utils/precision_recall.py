import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Tuple, List


# -----------------------------------------------------
#   Inception-v3 feature extractor using forward hook
#   returns pool3 features (2048-d)
# -----------------------------------------------------
class InceptionV3Features(nn.Module):
    """
    Wraps torchvision's inception_v3 and extracts pool3 (2048-d) features.
    No manual forward definition.
    """

    def __init__(self, resize_input=True, normalize_input=True):
        super().__init__()
        self.resize_input = resize_input
        self.normalize_input = normalize_input

        # Load pretrained Inception-v3
        try:
            weights = models.Inception_V3_Weights.IMAGENET1K_V1
            self.inception = models.inception_v3(weights=weights)
        except AttributeError:
            self.inception = models.inception_v3(pretrained=True)

        self.inception.eval()

        # Hook to capture pool3 activations
        self._features = None

        def hook_fn(module, inp, out):
            self._features = out.squeeze(-1).squeeze(-1)

        # pool3 is Inception’s final avgpool layer
        self.inception.avgpool.register_forward_hook(hook_fn)

        # ImageNet normalization params
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is in [0,1]
        if self.resize_input:
            x = F.interpolate(x, (299, 299), mode="bilinear", align_corners=False)
        if self.normalize_input:
            x = (x - self.mean) / self.std

        _ = self.inception(x)  # triggers hook
        return self._features.clone()  # [B, 2048]


# -----------------------------------------------------
#   Precision / Recall computation
# -----------------------------------------------------
@torch.no_grad()
def _compute_pr(real_features, gen_features, k=3):
    # Compute kNN radii
    dist_real = torch.cdist(real_features, real_features)
    dist_gen = torch.cdist(gen_features, gen_features)

    radii_real = dist_real.topk(k=k + 1, largest=False).values[:, -1]
    radii_gen = dist_gen.topk(k=k + 1, largest=False).values[:, -1]

    dist_rg = torch.cdist(real_features, gen_features)

    # Precision
    is_realistic = (dist_rg.T <= radii_real[None, :]).any(dim=1)
    precision = is_realistic.float().mean()

    # Recall
    is_covered = (dist_rg <= radii_gen[None, :]).any(dim=1)
    recall = is_covered.float().mean()

    return precision.cpu(), recall.cpu()


# -----------------------------------------------------
#   Metric class (torchmetrics-like API)
# -----------------------------------------------------
class PrecisionRecallInception(nn.Module):
    """
    torchmetrics-style:
        metric.update(imgs, real=True/False)
        metric.compute() -> (precision, recall)
        metric.reset()
    """

    def __init__(self, k=3, device="cpu"):
        super().__init__()
        self.k = k
        self.device_ = torch.device(device)

        self.feature_extractor = InceptionV3Features().to(self.device_)
        for p in self.feature_extractor.parameters():
            p.requires_grad = False
        self.feature_extractor.eval()

        self.reset()

    def reset(self):
        self._real_features = []
        self._gen_features = []

    @torch.no_grad()
    def update(self, imgs: torch.Tensor, real: bool):
        imgs = imgs.to(self.device_, dtype=torch.float32)
        feats = self.feature_extractor(imgs).cpu()

        if real:
            self._real_features.append(feats)
        else:
            self._gen_features.append(feats)

    @torch.no_grad()
    def compute(self):
        if not self._real_features or not self._gen_features:
            raise RuntimeError("Add both real and generated samples before compute().")

        real_feats = torch.cat(self._real_features).to(self.device_)
        gen_feats = torch.cat(self._gen_features).to(self.device_)

        precision, recall = _compute_pr(real_feats, gen_feats, k=self.k)
        return precision, recall
