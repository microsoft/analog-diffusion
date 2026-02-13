"""
Inpainting forward operator. Largely copied from https://github.com/NVlabs/RED-diff/blob/master/utils/degredations.py.
"""

import torch
import math

from adm.inverse_problems.forward_operators.abstract_forward_operator import (
    ForwardOperator,
)


class CenteredInpainting(ForwardOperator):
    """
    Forward operator for inpainting task.
    """

    def __init__(self, channels, img_dim, occlusion_factor, device):
        super().__init__((channels, img_dim, img_dim))
        self.channels = channels
        self.img_dim = img_dim
        self.occlusion_factor = occlusion_factor

        mask = torch.ones(1, self.channels, self.img_dim, self.img_dim)
        half_box_length = int(math.sqrt(self.img_dim**2 * occlusion_factor) // 2)
        mask[
            :,
            :,
            (self.img_dim // 2)
            - half_box_length : (self.img_dim // 2)
            + half_box_length,
            (self.img_dim // 2)
            - half_box_length : (self.img_dim // 2)
            + half_box_length,
        ] = 0
        mask = mask.reshape(1, self.channels, self.img_dim, self.img_dim)

        self.missing_indices = torch.where(mask.reshape(-1) == 0)[0]
        self.kept_indices = torch.where(mask.reshape(-1) == 1)[0]
        self._singulars = torch.ones(
            channels * img_dim**2 - self.missing_indices.shape[0]
        ).to(device)
        self.device = device

    def V(self, vec):
        temp = vec.clone().reshape(vec.shape[0], -1)
        out = torch.zeros_like(temp)
        # assert vec.size(0) == self.kept_indices.size(0)
        # n = vec.size(0)
        # for i in range(n):
        out[:, self.kept_indices] = temp[:, : self.kept_indices.shape[0]]
        out[:, self.missing_indices] = temp[:, self.kept_indices.shape[0] :]
        return out

    def Vt(self, vec):
        temp = vec.clone().reshape(vec.shape[0], -1)
        out = torch.zeros_like(temp)
        # assert vec.size(0) == self.kept_indices.size(0)
        # n = vec.size(0)
        # for i in range(n):
        out[:, : self.kept_indices.shape[0]] = temp[:, self.kept_indices]
        out[:, self.kept_indices.shape[0] :] = temp[:, self.missing_indices]
        return out

    def U(self, vec):
        return vec.clone().reshape(vec.shape[0], -1)

    def Ut(self, vec):
        return vec.clone().reshape(vec.shape[0], -1)

    def singulars(self):
        return self._singulars

    def add_zeros(self, vec):
        temp = torch.zeros(
            (vec.shape[0], self.channels * self.img_dim**2), device=vec.device
        )
        reshaped = vec.clone().reshape(vec.shape[0], -1)
        temp[:, : reshaped.shape[1]] = reshaped
        return temp

    def H(self, vec):
        """
        Multiplies the input vector by H
        """
        temp = self.Vt(vec)
        singulars = self.singulars()
        return self.U(singulars * temp[:, : singulars.shape[0]])

    def Ht(self, vec):
        """
        Multiplies the input vector by H transposed
        """
        temp = self.Ut(vec)
        singulars = self.singulars()
        return self.V(self.add_zeros(singulars * temp[:, : singulars.shape[0]]))

    def H_pinv(self, vec):
        """
        Multiplies the input vector by the pseudo inverse of H
        """
        temp = self.Ut(vec)  # (b, m) - > (b, m)
        singulars = self.singulars()  # (mxm, )
        nonzero_idx = singulars.nonzero().flatten()
        temp[:, nonzero_idx] = temp[:, nonzero_idx] / singulars[nonzero_idx]

        return self.V(self.add_zeros(temp))

    def corrupted_to_img(self, corrupted_image):
        """
        Converts a dense vector to an image with missing pixels
        """
        bs = corrupted_image.shape[0] if len(corrupted_image.shape) > 1 else 1
        temp = corrupted_image.clone().reshape(corrupted_image.shape[0], -1)
        out = torch.zeros(self.channels * self.img_dim**2, device=self.device)
        # assert vec.size(0) == self.kept_indices.size(0)
        # n = vec.size(0)
        # for i in range(n):
        out[self.kept_indices] = temp[: self.kept_indices.shape[0]]
        return out.reshape(bs, self.channels, self.img_dim, self.img_dim)
