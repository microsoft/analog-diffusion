"""
Copied from https://github.com/NVlabs/RED-diff/blob/master/utils/degredations.py (modified)
"""

from typing import Union, Tuple, List
from abc import ABC, abstractmethod
import numpy as np
import torch
from torch.nn import functional as F


class ForwardOperator(ABC):
    """
    A class replacing the SVD of a matrix H, perhaps efficiently.
    All input vectors are of shape (Batch, ...).
    All output vectors are of shape (Batch, DataDimension).
    """

    def __init__(self, img_shape: Union[Tuple[int], List[int], torch.Size]):
        self.img_shape = img_shape

    @abstractmethod
    def V(self, vec):
        """
        Multiplies the input vector by V
        """

    @abstractmethod
    def Vt(self, vec):
        """
        Multiplies the input vector by V transposed
        """

    @abstractmethod
    def U(self, vec):
        """
        Multiplies the input vector by U
        """

    @abstractmethod
    def Ut(self, vec):
        """
        Multiplies the input vector by U transposed
        """

    @abstractmethod
    def singulars(self):
        """
        Returns a vector containing the singular values. The shape of the vector should be the same as the smaller dimension (like U)
        """

    @abstractmethod
    def add_zeros(self, vec):
        """
        Adds trailing zeros to turn a vector from the small dimension (U) to the big dimension (V)
        """

    def __call__(self, vec):
        return self.H(vec)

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
        # temp[:, :singulars.shape[0]] = temp[:, :singulars.shape[0]] / singulars
        nonzero_idx = singulars.nonzero().flatten()
        temp[:, nonzero_idx] = temp[:, nonzero_idx] / singulars[nonzero_idx]

        return self.V(self.add_zeros(temp))

    def img_to_vec(self, img):
        return img.view(img.shape[0], -1)

    def vec_to_img(self, vec):
        return vec.view(vec.shape[0], *self.img_shape)

    def corrupted_to_img(self, corrupted_image):
        """
        Converts the corrupted data to image space.
        Some forward operators (e.g. inpainting) handle the corrupted data not in pixel space.
        """
        bs = corrupted_image.shape[0] if len(corrupted_image.shape) > 1 else 1
        return corrupted_image.reshape(bs, *self.img_shape)


class CustomForwardOperator(ForwardOperator):
    """
    A memory inefficient implementation for any general degradation H.
    """

    def __init__(self, H):
        super().__init__(H.shape[-1])
        self._U, self._singulars, self._V = torch.svd(H, some=False)
        self._Vt = self._V.transpose(0, 1)
        self._Ut = self._U.transpose(0, 1)

        ZERO = 1e-3
        self._singulars[self._singulars < ZERO] = 0
        print(len([x.item() for x in self._singulars if x == 0]))

    def mat_by_vec(self, M, v):
        vshape = v.shape[1]
        if len(v.shape) > 2:
            vshape = vshape * v.shape[2]
        if len(v.shape) > 3:
            vshape = vshape * v.shape[3]
        return torch.matmul(M, v.view(v.shape[0], vshape, 1)).view(
            v.shape[0], M.shape[0]
        )

    def V(self, vec):
        return self.mat_by_vec(self._V, vec.clone())

    def Vt(self, vec):
        return self.mat_by_vec(self._Vt, vec.clone())

    def U(self, vec):
        return self.mat_by_vec(self._U, vec.clone())

    def Ut(self, vec):
        return self.mat_by_vec(self._Ut, vec.clone())

    def singulars(self):
        return self._singulars

    def add_zeros(self, vec):
        out = torch.zeros(vec.shape[0], self._V.shape[0], device=vec.device)
        out[:, : self._U.shape[0]] = vec.clone().reshape(vec.shape[0], -1)
        return out


# FIXME: Sparse forward operator is currently not compatible with our inheritance structure

# class SparseForwardOperator(CustomForwardOperator):
#     def __init__(self, U, S, V):
#         self._U = U.to_sparse()
#         self._V = V.to_sparse()
#         self._singulars = S
#         ZERO = 1e-6
#         self._singulars[self._singulars < ZERO] = 0

#     def mat_by_vec(self, M, v):
#         vshape = v.shape[1]
#         if len(v.shape) > 2:
#             vshape = vshape * v.shape[2]
#         if len(v.shape) > 3:
#             vshape = vshape * v.shape[3]

#         return torch.sparse.mm(M, v.view(v.shape[0], vshape, 1)).view(
#             v.shape[0], M.shape[0]
#         )
