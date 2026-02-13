"""
MRI forward operator.
"""

import torch
import numpy as np

from adm.inverse_problems.forward_operators.abstract_forward_operator import (
    ForwardOperator,
)
from adm.inverse_problems.utils.fft import fft, ifft


class MRIReconstruction(ForwardOperator):
    """
    Forward operator for inpainting task.
    """

    def __init__(self, channels, img_dim, R, device):
        super().__init__((channels, img_dim, img_dim))
        self.channels = channels
        self.img_dim = img_dim
        self.R = R
        self.device = device
        self.sample_mat = get_mask((1, img_dim, img_dim), R=R).to(device)

    def V(self, vec):
        """
        Multiplies the input vector by V
        """
        raise NotImplementedError

    def Vt(self, vec):
        """
        Multiplies the input vector by V transposed
        """
        raise NotImplementedError

    def U(self, vec):
        """
        Multiplies the input vector by U
        """
        raise NotImplementedError

    def Ut(self, vec):
        """
        Multiplies the input vector by U transposed
        """
        raise NotImplementedError

    def singulars(self):
        """
        Returns a vector containing the singular values. The shape of the vector should be the same as the smaller dimension (like U)
        """
        raise NotImplementedError

    def add_zeros(self, vec):
        """
        Adds trailing zeros to turn a vector from the small dimension (U) to the big dimension (V)
        """
        raise NotImplementedError

    def __call__(self, vec, sens_mat):
        return self.H(vec, sens_mat)

    def H(self, vec, sens_mat):
        """
        Multiplies the input vector by H
        """
        x = self.vec_to_img(vec)
        # image shape: [B,1,H,W]
        # maps shape:  [B,C,H,W]
        # mask shape: [B,1,H,W]
        x_cplx = torch.view_as_complex(x.permute(0, -2, -1, 1).contiguous())[
            :, None, ...
        ]
        coil_imgs = sens_mat * x_cplx
        coil_ksp = fft(coil_imgs)
        sampled_ksp = self.sample_mat * coil_ksp
        return sampled_ksp

    def Ht(self, vec):
        """
        Multiplies the input vector by H transposed
        """
        raise NotImplementedError

        # # vec to img
        # y = y.view(vec.shape[0], 1, self.img_dim, self.img_dim)
        # # ksp shape:  [B,1,H,W]
        # # maps shape: [B,C,H,W]
        # # mask shape: [B,1,H,W]
        # sampled_ksp = self.mask * y
        # coil_imgs = ifft(sampled_ksp)
        # img_out = torch.sum(
        #     torch.conj(sens_mat) * coil_imgs, dim=1
        # )  # sum over coil dimension
        # real_img_out = torch.view_as_real(img_out).permute(0, -1, 1, 2).contiguous()
        # return real_img_out

    def H_pinv(self, vec):
        """
        Multiplies the input vector by the pseudo inverse of H
        """
        raise NotImplementedError


# our old implementation
# class MRIRecon_utils:
#     def __init__(self, mask, maps):
#         self.mask = mask
#         self.maps = maps

#     def forward(self, x):
#         # image shape: [B,1,H,W]
#         # maps shape:  [B,C,H,W]
#         # mask shape: [B,1,H,W]
#         x_cplx = torch.view_as_complex(x.permute(0, -2, -1, 1).contiguous())[
#             :, None, ...
#         ]
#         coil_imgs = self.maps * x_cplx
#         coil_ksp = fft(coil_imgs)
#         sampled_ksp = self.mask * coil_ksp
#         return sampled_ksp

#     def adjoint(self, y):
#         # ksp shape:  [B,1,H,W]
#         # maps shape: [B,C,H,W]
#         # mask shape: [B,1,H,W]

#         sampled_ksp = self.mask * y
#         coil_imgs = ifft(sampled_ksp)
#         img_out = torch.sum(
#             torch.conj(self.maps) * coil_imgs, dim=1
#         )  # sum over coil dimension
#         real_img_out = torch.view_as_real(img_out).permute(0, -1, 1, 2).contiguous()
#         return real_img_out


# sampling pattern for MRI (assumes vertical sampling)
def get_mask(ksp_shape, R=4, ACS_perc=0.06, mask_type="random"):
    mask = torch.zeros(ksp_shape)
    avail_pe = np.arange(ksp_shape[-1])  # assumes vertical smapling patterns
    total_lines_to_sample = ksp_shape[-1] // R
    ACS_size = int(ksp_shape[-1] * ACS_perc)
    ACS_start = int(ksp_shape[-1] // 2 - ACS_size // 2)
    ACS_end = ACS_start + ACS_size
    mask[..., :, ACS_start:ACS_end] = 1
    total_outer = ksp_shape[-1] - ACS_size
    # remove ACS region from avail_pe
    avail_pe = np.delete(avail_pe, np.arange(ACS_start, ACS_end))
    remain_count = total_lines_to_sample - ACS_size

    if mask_type == "random":
        np.random.shuffle(avail_pe)
        mask[..., avail_pe[:remain_count]] = 1

    if mask_type == "equispaced":
        R_new = total_outer // (remain_count)
        mask[..., avail_pe[::R_new]] = 1

    return mask
