import torch.nn as nn
import torch

from adm.models.aoc.digital_twin.structured_model import StructuredAOCMatrixModel


class SequentialAsBlockmatrix(nn.Module):

    def __init__(
        self,
        matrix_structure: StructuredAOCMatrixModel,
        init_scale: float,
        tanh_before_matmul: bool,
        scale_tanh_like_aoc: bool,
    ):
        """
        A simplified minimalistic version of the digital twin `AOCCell`.
        Takes an instance of `StructuredAOCMatrixModel`,
        which maps a possibly multi-layer model to a single blockmatrix
        and implements the same calculations as the `AOCCell` but without any non-idealities.
        """
        super().__init__()
        self.matrix_structure = matrix_structure
        self.tanh_before_matmul = tanh_before_matmul
        self.scale_tanh_like_aoc = scale_tanh_like_aoc
        self.scale = torch.tensor(init_scale)

    def matrix_operation(self, z, tanh_first=True):
        if self.scale_tanh_like_aoc:
            tanh_input_scale = 4.99
            tanh_output_scale = 0.002
        else:
            tanh_input_scale = 1.0
            tanh_output_scale = 1.0

        if tanh_first and self.matrix_structure.apply_tanh_to_indices is not None:
            z = torch.where(
                self.matrix_structure.apply_tanh_to_indices,
                tanh_output_scale * torch.tanh(z * tanh_input_scale),
                z,
            )

        # Same as in AOCCell (right-matmul); build_aoc_matrix transposes matrix to right-matmul convention
        z = z @ self.matrix

        if not tanh_first and self.matrix_structure.apply_tanh_to_indices is not None:
            z = torch.where(
                self.matrix_structure.apply_tanh_to_indices,
                tanh_output_scale * torch.tanh(z * tanh_input_scale),
                z,
            )
        return z

    def forward(self, z, x=0.0):
        Wz = self.matrix_operation(z, tanh_first=self.tanh_before_matmul)
        bias = self.matrix_structure.build_aoc_bias()
        z = Wz + bias + x
        return z

    @property
    def matrix_size(self):
        return self.matrix_structure.matrix_size

    def build_aoc_vector_from_input(self, x):
        """
        Build the AOC vector from the input.
        This is a simple linear layer that maps the input to the AOC vector.
        """
        return self.matrix_structure.build_aoc_vector_from_input(x)

    def get_output_from_aoc_vector(self, z):
        """
        Get the output from the AOC vector.
        This is a simple linear layer that maps the AOC vector to the output.
        """
        return self.matrix_structure.get_output_from_aoc_vector(z)

    @property
    def matrix(self):
        return self.scale * self.matrix_structure.build_aoc_matrix()

    @property
    def bias(self):
        return self.matrix_structure.build_aoc_bias()
