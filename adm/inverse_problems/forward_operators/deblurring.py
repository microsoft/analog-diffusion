"""
Deblurring forward operator.
Largely copied from https://github.com/NVlabs/RED-diff/blob/master/utils/degredations.py.
"""

import torch
from scipy import signal
import numpy as np
from adm.inverse_problems.forward_operators.abstract_forward_operator import (
    ForwardOperator,
)


class GaussianDeblurring(ForwardOperator):

    def __init__(self, channels, img_dim, kernel_size, blur_std, device):
        super().__init__((channels, img_dim, img_dim))
        self.kernel_size = kernel_size
        self.blur_std = blur_std
        self.img_dim = img_dim
        self.channels = channels

        raise NotImplementedError(
            "This forward operator implementation doesn't make any sense."
        )

        kernel = torch.Tensor(gaussian_kernel(kernel_size, blur_std), device)

        # build 1D conv matrix
        H_small = torch.zeros(img_dim, img_dim, device=device)
        for i in range(img_dim):
            for j in range(i - kernel.shape[0] // 2, i + kernel.shape[0] // 2):
                if j < 0 or j >= img_dim:
                    continue
                H_small[i, j] = kernel[j - i + kernel.shape[0] // 2]
        # get the svd of the 1D conv
        self.U_small, self.singulars_small, self.V_small = torch.svd(
            H_small, some=False
        )
        ZERO = 3e-2
        self.singulars_small[self.singulars_small < ZERO] = 0
        # calculate the singular values of the big matrix
        self._singulars = torch.matmul(
            self.singulars_small.reshape(img_dim, 1),
            self.singulars_small.reshape(1, img_dim),
        ).reshape(img_dim**2)
        # sort the big matrix singulars and save the permutation
        self._singulars, self._perm = self._singulars.sort(
            descending=True
        )  # , stable=True)

    def V(self, vec):
        # invert the permutation
        temp = torch.zeros(
            vec.shape[0], self.img_dim**2, self.channels, device=vec.device
        )
        temp[:, self._perm, :] = vec.clone().reshape(
            vec.shape[0], self.img_dim**2, self.channels
        )
        temp = temp.permute(0, 2, 1)
        # multiply the image by V from the left and by V^T from the right
        out = self.mat_by_img(self.V_small, temp)
        out = self.img_by_mat(out, self.V_small.transpose(0, 1)).reshape(
            vec.shape[0], -1
        )
        return out

    def Vt(self, vec):
        # multiply the image by V^T from the left and by V from the right
        temp = self.mat_by_img(self.V_small.transpose(0, 1), vec.clone())
        temp = self.img_by_mat(temp, self.V_small).reshape(
            vec.shape[0], self.channels, -1
        )
        # permute the entries according to the singular values
        temp = temp[:, :, self._perm].permute(0, 2, 1)
        return temp.reshape(vec.shape[0], -1)

    def U(self, vec):
        # invert the permutation
        temp = torch.zeros(
            vec.shape[0], self.img_dim**2, self.channels, device=vec.device
        )
        temp[:, self._perm, :] = vec.clone().reshape(
            vec.shape[0], self.img_dim**2, self.channels
        )
        temp = temp.permute(0, 2, 1)
        # multiply the image by U from the left and by U^T from the right
        out = self.mat_by_img(self.U_small, temp)
        out = self.img_by_mat(out, self.U_small.transpose(0, 1)).reshape(
            vec.shape[0], -1
        )
        return out

    def Ut(self, vec):
        # multiply the image by U^T from the left and by U from the right
        temp = self.mat_by_img(self.U_small.transpose(0, 1), vec.clone())
        temp = self.img_by_mat(temp, self.U_small).reshape(
            vec.shape[0], self.channels, -1
        )
        # permute the entries according to the singular values
        temp = temp[:, :, self._perm].permute(0, 2, 1)
        return temp.reshape(vec.shape[0], -1)

    def singulars(self):
        return self._singulars.repeat(1, 3).reshape(-1)

    def add_zeros(self, vec):
        return vec.clone().reshape(vec.shape[0], -1)

    def mat_by_img(self, M, v):
        return torch.matmul(
            M, v.reshape(v.shape[0] * self.channels, self.img_dim, self.img_dim)
        ).reshape(v.shape[0], self.channels, M.shape[0], self.img_dim)

    def img_by_mat(self, v, M):
        return torch.matmul(
            v.reshape(v.shape[0] * self.channels, self.img_dim, self.img_dim), M
        ).reshape(v.shape[0], self.channels, self.img_dim, M.shape[1])


def gaussian_kernel(size, std):
    """Returns a 2D Gaussian kernel array."""
    kernel_1d = signal.windows.gaussian(size, std=std).reshape(size, 1)
    kernel_2d = np.outer(kernel_1d, kernel_1d)
    return kernel_2d
