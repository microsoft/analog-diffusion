"""

Contains classes for building AOC models from sequential torch models.
The current AOC hardware can carry out a single vector-matrix multiplication per iteration.
Multi-layer models can be implemented by using a sub-diagonal blockmatrix structure.
This module allows defining sequential models and building the corresponding AOC matrix and bias.
The `StructuredAOCMatrixModel` instances can be passed to the AIMLinear layer.

Warning: AOC operates using a x^T W convention. Therefore, matrices need to be transposed once generated.
"""

from typing import List, Tuple, Union, Optional
from abc import ABC, abstractmethod
import torch
from torch import Tensor
from torch.nn import (
    Module,
    Linear,
    Sequential,
    ParameterList,
    Parameter,
    Tanh,
)
from torch import nn
import numpy as np
from adm.models.aoc.digital_twin.block_matrices import (
    blockmatrix,
)


def to_aoc_matrix_convention(matrix: Tensor) -> Tensor:
    """
    Transposes a matrix to the AOC convention.
    """
    return matrix.T


def from_aoc_matrix_convention(matrix: Tensor) -> Tensor:
    """
    Transposes a matrix to the torch convention.
    """
    return matrix.T


class StructuredAOCMatrixModel(Module, ABC):
    """
    Base class for building an AOC model (weight, bias, activations) from a sequential (multi-layer) torch model.
    Pass this to AIMLinear as argument `aoc_model`.
    """

    def __init__(
        self,
        weights: List[Tensor],
        biases: List[Tensor],
        apply_tanh_to_layer: List[bool],
        layer_order: Optional[List[int]] = None,
        input_positions: Optional[List[int]] = None,
        output_positions: Optional[List[int]] = None,
    ):
        """
        Args:
            weights: List[Tensor] : Weights of the model.
            biases: List[Tensor] : Biases of the model.
            apply_tanh_to_layer: List[bool] : Determines if non-linearities are applied to the layers.
        """
        super().__init__()
        self._matrix_size = None
        self._init_weights_and_biases(weights, biases, apply_tanh_to_layer)

        if len(weights) > 1:
            assert (
                input_positions is None and output_positions is None
            ), "Input and output positions are fixed by the layers and layer order for multi-layer models, must be set to None."

        self.input_dim = self.layer_shapes[0][1]
        self.output_dim = self.layer_shapes[-1][0]
        self.input_positions = input_positions
        self.output_positions = output_positions
        self.register_buffer("apply_tanh_to_indices", self.get_tanh_indices())

    @property
    def num_layers(self) -> int:
        """
        Return number of layers in the sequential model.
        """
        return len(self.layer_shapes)

    @property
    def layer_shapes(self) -> List[Tuple[int, int]]:
        """
        Return shapes of the layers in the sequential model.
        Layer shapes might change in `_init_weights_and_biases`, re-calculate it for safety.

        """
        return [w.shape for w in self.weights]

    @property
    def matrix_size(self) -> Tuple[int, int]:
        """
        Return size of AOC matrix.
        """
        if self._matrix_size is None:
            self._matrix_size = self.build_aoc_matrix().shape
        assert self._matrix_size is not None, "Matrix size not initialized."
        return self._matrix_size

    @classmethod
    def from_torch_model(
        cls,
        torch_model: torch.nn.Module,
        apply_tanh_to_layer: Optional[List[bool]] = None,
        layer_order: Optional[List[int]] = None,
        input_positions: Optional[List[int]] = None,
        output_positions: Optional[List[int]] = None,
        **kwargs,
    ) -> "StructuredAOCMatrixModel":
        """
        Builds a StructuredAOCMatrixModel from any model inheriting from torch.nn.Module.
        If argument `apply_tanh_to_layer` is not provided, the non-linearities are taken from the torch model.

        Args:
            torch_model: The torch model to convert.
            apply_tanh_to_layer: List of booleans indicating which layers should have Tanh applied.
            input_dim: The input dimension of the model.
            output_dim: The output dimension of the model.
            layer_order: The order of the layers in the model.
            input_positions: The input positions of the model. Should only be passed if the model has a single layer.
            output_positions: The output positions of the model. Should only be passed if the model has a single layer.
        """
        weights, biases, apply_tanh_torch_model = get_structure_from_torch_model(
            torch_model
        )

        if apply_tanh_to_layer is None:
            apply_tanh_to_layer = apply_tanh_torch_model
        else:
            assert not any(
                apply_tanh_to_layer
            ), "Got non-linearities from torch_model but also set them manually."

        matrix_structure = cls(
            weights,
            biases,
            apply_tanh_to_layer,
            layer_order,
            input_positions,
            output_positions,
            **kwargs,
        )

        return matrix_structure

    @classmethod
    def from_aoc_components(
        cls,
        aoc_matrix: torch.Tensor,
        aoc_bias: torch.Tensor,
        apply_tanh_to_layer: List[bool],
        layer_shapes: List[Tuple[int, int]],
        layer_order: Optional[List[int]] = None,
        input_positions: Optional[List[int]] = None,
        output_positions: Optional[List[int]] = None,
        **kwargs,
    ) -> "StructuredAOCMatrixModel":
        """
        Builds a StructuredAOCMatrixModel from AOC components.
        The matrix has to be in AOC matrix convention.
        """
        aoc_matrix = from_aoc_matrix_convention(aoc_matrix)
        weights, biases = cls._get_structure_from_aoc_components(
            aoc_matrix, aoc_bias, layer_shapes
        )
        return cls(
            weights,
            biases,
            apply_tanh_to_layer,
            layer_order,
            input_positions,
            output_positions,
            **kwargs,
        )

    @abstractmethod
    def _build_aoc_matrix(self) -> Tensor:
        """
        Build the AOC matrix from the weights of the sequential model.
        Returns the matrix in AOC matrix convention.
        """

    @abstractmethod
    def build_aoc_bias(self) -> Tensor:
        """
        Builds the AOC bias vector from the biases of the sequential model.
        """

    @abstractmethod
    def get_tanh_indices(self) -> torch.BoolTensor:
        """
        Determines to which indices of the aoc vector non-linearity should be applied.
        """

    @abstractmethod
    def get_output_from_aoc_vector(self, x: Tensor) -> Tensor:
        """
        Extracts the components of the AOC vector containing the output of the multi-layer model.
        """

    @staticmethod
    @abstractmethod
    def _get_structure_from_aoc_components(
        aoc_matrix: torch.Tensor,
        aoc_bias: torch.Tensor,
        layer_shapes: List[Tuple[int, int]],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Extracts weights and biases from AOC matrix and bias vector.
        """

    def _init_weights_and_biases(
        self,
        weights: List[Tensor],
        biases: List[Tensor],
        apply_tanh_to_layer: List[bool],
    ) -> None:
        """
        Initializes weights and biases from a torch model.
        """
        self.weights = ParameterList(
            [Parameter(w, requires_grad=True) for w in weights]
        )

        self.biases = ParameterList(
            [
                Parameter(b, requires_grad=True if b is not None else False)
                for b in biases
            ]
        )

        self.apply_tanh_to_layer = apply_tanh_to_layer

    def _fill_bias_with_zeros(self, biases: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Fills biases that have not been set in `torch_model` with zeros.
        """
        for i, b in enumerate(biases):
            if len(b) == 0:
                biases[i] = torch.zeros(
                    self.layer_shapes[i][0],
                    requires_grad=False,
                    device=biases[0].device,
                )
        return biases

    def build_aoc_vector_from_input(self, x: Tensor) -> Tensor:
        """
        Pads the input vector to the dimension of the AOC matrix keeping the d-dimensional input in the first d components.
        """
        assert len(x.shape) == 2, "Input must be 2D (bs, dim)."
        if x.shape[1] < self.matrix_size[1]:
            x = torch.cat(
                [
                    x,
                    torch.zeros(x.shape[0], self.matrix_size[1] - x.shape[1]).to(
                        x.device
                    ),
                ],
                dim=1,
            )
        return x

    def aoc_iter(self, x: Tensor) -> Tensor:
        """
        A single AOC iteration. Used only for debugging.
        """
        x = torch.matmul(x, self.build_aoc_matrix())
        x = x + self.build_aoc_bias()
        if self.apply_tanh_to_indices is not None:
            x = torch.where(self.apply_tanh_to_indices, torch.tanh(x), x)
        return x

    def forward(self, x: Tensor) -> Tensor:
        """
        A full forward pass through the sequential model. Used only for debugging.
        """
        x = self.build_aoc_vector_from_input(x)
        for _ in range(self.num_layers):
            x = self.aoc_iter(x)
        return self.get_output_from_aoc_vector(x)

    def insert_at_layer(
        self,
        z: torch.Tensor,
        new_values: torch.Tensor,
        neuron_layer_index: int,
    ) -> torch.Tensor:
        """
        Write new values to a specific layer of the neural state vector z.
        Note that this mutates the input z!
        Args:
            model: The model
            z: The states (dim: batch_size x total_number_neurons in the hidden layers)
            neuron_layer_index: The index of the neuron layer to write to. This is different from
            the typical layer index which normally counts the weight matrices.
            new_values: The new values to write to the layer (dim: batch_size x number_neurons_in_layer)
        returns:
            z: The updated states
        """
        # Check that the block number is within the number of hidden layers

        assert neuron_layer_index >= 0
        dyadic_neurons = isinstance(self, DualPropAOCModel)
        num_neural_layers = (
            self.num_layers + 1
        )  # count the number of neurons, not weight matrices
        max_index = num_neural_layers if not dyadic_neurons else 2 * num_neural_layers
        assert neuron_layer_index < max_index
        # stich together the shapes of the layers [[7, 5], [13, 7]] -> [5, 7, 13]
        unrolled_layer_shapes = [shape[1] for shape in self.layer_shapes] + [
            self.layer_shapes[-1][0]
        ]

        def _location_in_hidden_state(start_idx: int, end_idx: int) -> int:
            return sum(unrolled_layer_shapes[start_idx:end_idx])

        # Extract the start and end indices for the layer
        if neuron_layer_index < num_neural_layers:
            start_index = _location_in_hidden_state(0, neuron_layer_index)
            end_index = _location_in_hidden_state(0, neuron_layer_index + 1)
        else:  # This branch is only entered if dyadic_neurons is True
            start_index = self.matrix_size[0] // 2 + _location_in_hidden_state(
                0, neuron_layer_index - num_neural_layers
            )
            end_index = self.matrix_size[0] // 2 + _location_in_hidden_state(
                0, neuron_layer_index - num_neural_layers + 1
            )

        # Check that the new values have the correct shape
        assert new_values.size(1) == (
            end_index - start_index
        ), f"New values shape {new_values.size(1)} does not match layer shape {end_index - start_index}."

        # Write the new values to the layer
        z[:, start_index:end_index] = new_values
        return z

    def build_aoc_matrix(self) -> Tensor:
        """
        Builds the AOC matrix for the sequential model.
        """
        aoc_matrix = self._build_aoc_matrix()

        # AOC uses x^T W convention, so need to transpose W
        aoc_matrix = to_aoc_matrix_convention(aoc_matrix)
        return aoc_matrix

    def scale_weights(self, scale: Union[float, list[float]]) -> None:
        """
        Scales the weights of the model by a given factor.
        """
        if isinstance(scale, list):
            assert len(scale) == len(
                self.weights
            ), "Scale list must match number of weights."
            scale = torch.tensor(scale, device=self.weights[0].device)
        else:
            scale = [scale] * len(self.weights)
            scale = torch.tensor(scale, device=self.weights[0].device)

        for i, (w, s) in enumerate(zip(self.weights, scale)):
            self.weights[i].data = w.data * s


class FeedbackAOCModel(StructuredAOCMatrixModel):
    """
    Builds block matrix and corresponding bias/non-linearity vector for sequential model with feedback of form
    A = [[0, 0, M_2],
        [M_0, 0, 0],
        [0, M_1, 0],]
    If a single layer model is provided, builds a (dense) single layer model. In this case this is equivalent to a feedforward model.
    """

    def __init__(
        self,
        weights: List[Tensor],
        biases: List[Tensor],
        apply_tanh_to_layer: List[bool],
        layer_order: Optional[List[int]] = None,
        input_positions: Optional[List[int]] = None,
        output_positions: Optional[List[int]] = None,
        read_in_out_positions: Optional[List[int]] = None,
    ):
        """
        Args:
            weights: List[Tensor] : Weights of the model.
            biases: List[Tensor] : Biases of the model.
            apply_tanh_to_layer: List[bool] : Determines if non-linearities are applied to the layers.
            layer_order: Optional[List[int]] : Order of the layers in the AOC blockmatrix from top to bottom. If not provided, uses the default order described above.
        """
        super().__init__(
            weights,
            biases,
            apply_tanh_to_layer,
            layer_order,
            input_positions=read_in_out_positions,
            output_positions=read_in_out_positions,
        )

        if layer_order is None:
            # Order of layer output in AOC blockmatrix
            layer_order = np.roll(np.arange(len(self.weights)), 1).tolist()

        self.layer_order = list(layer_order)
        self.blockmatrix_structure, self.input_positions, self.output_positions = (
            self._set_slm_structure(input_positions, output_positions)
        )

    def _set_slm_structure(self, input_positions, output_positions):
        """
        Sets the blockmatrix structure for the SLM.
        """

        if len(self.weights) == 1:
            # Single layer model, no need to build blockmatrix structure
            if input_positions is None:
                input_positions = np.arange(self.weights[0].shape[0]).tolist()

            if output_positions is None:
                output_positions = np.arange(self.weights[0].shape[0]).tolist()

            blockmatrix_structure = None

        else:
            # Multi-layer model, build matrix structure and figure out input/output positions
            assert (
                input_positions is None and output_positions is None
            ), "Explicitly setting read_in_out_positions is not allowed for multi-layer model."

            blockmatrix_structure = np.empty((self.num_layers, self.num_layers))
            blockmatrix_structure.fill(None)

            order = np.argsort(self.layer_order)
            for weight_idx, curr_layer_idx in enumerate(order):
                prev_layer_idx = order[weight_idx - 1]
                blockmatrix_structure[curr_layer_idx, prev_layer_idx] = weight_idx

            sorted_layers = np.argsort(self.layer_order)
            out_shapes = [w.shape[0] for w in self.weights]
            out_shapes_perm = np.asarray(out_shapes)[self.layer_order]
            out_dims = np.cumsum([0] + out_shapes_perm.squeeze().astype(int).tolist())
            output_positions = np.arange(
                out_dims[sorted_layers[-1]],
                out_dims[sorted_layers[-1] + 1],
            )
            input_positions = output_positions

        return blockmatrix_structure, input_positions, output_positions

    def _build_aoc_matrix(self) -> Tensor:
        if self.num_layers == 1:
            return self.weights[0]

        matrix = []
        for rows in self.blockmatrix_structure:
            row = []
            for entry in rows:
                if str(entry) == "nan":
                    row.append(0)
                else:
                    row.append(self.weights[int(entry)])
            matrix.append(row)

        return blockmatrix(matrix)

    def build_aoc_bias(self) -> Tensor:
        """
        Builds the AOC bias vector for the feedback model.
        """
        biases = list(self.biases)
        biases = self._fill_bias_with_zeros(biases)

        if self.num_layers == 1:
            return biases[0]

        biases = [biases[i] for i in self.layer_order]
        aoc_bias = torch.concat(biases, dim=0).reshape(1, -1)
        return aoc_bias

    def get_tanh_indices(self) -> torch.BoolTensor:
        """
        Extracts indices of AOC vector to apply tanh to.
        """
        if self.num_layers == 1:
            return torch.BoolTensor(
                self.apply_tanh_to_layer * self.weights[0].shape[0]
            ).reshape(1, -1)

        # Non-linearity is applied before matmul -> n-th non-linearity needs to act on (n+1)-st blockentries
        apply_tanh_to_layer_shifted = (
            self.apply_tanh_to_layer[-1:] + self.apply_tanh_to_layer[:-1]
        )

        # Get the lengths of the respective outputs to apply the tanh to
        output_lengths = [shape[0] for shape in self.layer_shapes]
        output_lengths_shifted = output_lengths[-1:] + output_lengths[:-1]
        apply_tanh_to_index = []
        for l, apply_tanh in zip(output_lengths_shifted, apply_tanh_to_layer_shifted):
            apply_tanh_to_index.extend(l * [apply_tanh])

        apply_tanh_to_index = torch.BoolTensor(apply_tanh_to_index).reshape(1, -1)
        return apply_tanh_to_index

    def build_aoc_vector_from_input(self, x: Tensor) -> Tensor:
        """
        Pads the input vector to the dimension of the AOC matrix keeping the d-dimensional input in the first d components.
        """
        assert len(x.shape) == 2, "Input must be 2D (bs, dim)."

        if x.shape[1] == self.matrix_size[1]:
            return x

        padded = torch.zeros(x.shape[0], self.matrix_size[1], device=x.device)
        padded[:, self.input_positions] = x
        return padded

    def get_output_from_aoc_vector(self, x: Tensor) -> Tensor:
        """
        Select components of AOC vector corresponding to the output of the multi-layer model.
        """
        assert x.shape[1] == self.matrix_size[1], "Input must be AOC sized."
        return x[:, self.output_positions]

    @staticmethod
    def _get_structure_from_aoc_components(
        aoc_matrix: Tensor,
        aoc_bias: Tensor,
        layer_shapes: List[Tuple[int, int]],
    ) -> Tuple[List[Tensor], List[Tensor]]:
        """
        Extracts weights and biases from AOC components.
        """
        # Remove batch dimensiona from bias
        aoc_bias = aoc_bias.squeeze()

        if len(layer_shapes) == 1:
            return [aoc_matrix], [aoc_bias]

        weights = []
        biases = []

        input_shape = layer_shapes[0][1]
        output_shape = layer_shapes[-1][0]

        row = input_shape
        column = 0
        for shape in layer_shapes[:-1]:
            weights.append(aoc_matrix[row : row + shape[0], column : column + shape[1]])
            biases.append(aoc_bias[row : row + shape[0]])
            row = row + shape[0]
            column = column + shape[1]

        # Final layer is places in first blockrow
        weights.append(aoc_matrix[:output_shape, -output_shape:])
        biases.append(aoc_bias[:output_shape])
        return weights, biases


class FeedforwardAOCModel(StructuredAOCMatrixModel):
    """
    Builds block matrix and corresponding bias/non-linearity vector for sequential model with feedback of form
    A = [[0, 0, 0],
        [M_0, 0, 0],
        [0, M_1, 0]]
    Note when using this we need to inject the input (x,0,...,0) at each iteration, otherwise the result gets lost.
    If a non-linearity is applied to the last layer, need to add an additional row to obtain a matrix of the form
    A = [[0, 0, 0, 0],
        [M_0, 0, 0, 0],
        [0, M_1, 0, 0],
        [0, 0, I, 0]]
    If a single layer model is provided, builds a (dense) single layer model. In this case this is equivalent to a feedback model.
    """

    # FIXME: To be accurate this should be there but don't want this now
    # def _init_weights_and_biases(
    #     self,
    #     weights: List[Tensor],
    #     biases: List[Tensor],
    #     apply_tanh_to_layer: List[bool],
    # ) -> None:
    #     """
    #     Before initializing weights and biases, add an identity row to the weights and corresponding zeros to the biases if the last layer has a non-linearity.
    #     """
    #     output_dim = weights[-1].shape[0]

    #     if len(weights) > 1 and apply_tanh_to_layer[-1]:
    #         weights.append(torch.eye(output_dim))
    #         biases.append(torch.zeros(output_dim))
    #         apply_tanh_to_layer.append(False)

    #     super()._init_weights_and_biases(weights, biases, apply_tanh_to_layer)

    def __init__(
        self,
        weights: List[Tensor],
        biases: List[Tensor],
        apply_tanh_to_layer: List[bool],
        layer_order: Optional[List[int]] = None,
        input_positions: Optional[List[int]] = None,
        output_positions: Optional[List[int]] = None,
    ) -> None:
        """
        Args:
        weights: List of weight tensors for each layer.
        biases: List of bias tensors for each layer.
        apply_tanh_to_layer: List of booleans indicating whether to apply tanh to each layer.
        layer_order: Optional list specifying the order of layers (row order).
        input_positions: Optional list specifying the input positions for each layer.
        output_positions: Optional list specifying the output positions for each layer.
        """

        super().__init__(weights, biases, apply_tanh_to_layer)

        if layer_order is None:
            # Order of layer output in AOC blockmatrix, FFN needs 1 more "layer" to write output into
            self.layer_order = np.roll(np.arange(len(self.weights) + 1), 1).tolist()
        else:
            assert (
                len(layer_order) == len(self.weights) + 1
            ), "Layer order must match number of layers + 1 in/out layer."
            self.layer_order = list(layer_order)

        self.blockmatrix_structure, self.input_positions, self.output_positions = (
            self._set_slm_structure(input_positions, output_positions)
        )

    def _set_slm_structure(self, input_positions, output_positions) -> Tensor:
        """
        Sets the blockmatrix structure for the SLM.
        """

        if len(self.weights) == 1:
            # Single layer model, no need to build blockmatrix structure
            if input_positions is None:
                input_positions = np.arange(self.weights[0].shape[0]).tolist()

            if output_positions is None:
                output_positions = np.arange(self.weights[0].shape[0]).tolist()

            blockmatrix_structure = None

        else:
            # Multi-layer model, build matrix structure and figure out input/output positions
            assert (
                input_positions is None and output_positions is None
            ), "Explicitly setting read_in_out_positions is not allowed for multi-layer model."

            blockmatrix_structure = np.empty((self.num_layers + 1, self.num_layers + 1))
            blockmatrix_structure.fill(None)

            assert (
                len(self.layer_order) == self.num_layers + 1
            ), "Layer order must match number of layers + 1 in/out layer."

            order = np.argsort(self.layer_order)
            for weight_idx, curr_layer_idx in enumerate(order):
                prev_layer_idx = order[weight_idx - 1]
                if weight_idx == len(order) - 1:
                    blockmatrix_structure[curr_layer_idx, prev_layer_idx] = "inf"
                else:
                    blockmatrix_structure[curr_layer_idx, prev_layer_idx] = weight_idx

            weights = list(self.weights) + [
                torch.zeros(self.output_dim, self.input_dim)
            ]
            sorted_layers_rowwise = np.argsort(self.layer_order)
            layer_order_columnwise = [
                entry
                for row in blockmatrix_structure.T
                for entry in row
                if str(entry) != "nan"
            ]
            self.layer_order_columnwise = [
                int(l) if l != np.inf else (len(layer_order_columnwise) - 1)
                for l in layer_order_columnwise
            ]

            in_shapes = [w.shape[1] for w in weights]
            in_shapes_perm = np.asarray(in_shapes)[self.layer_order_columnwise]
            in_dims = np.cumsum([0] + in_shapes_perm.squeeze().tolist())
            input_positions = np.arange(
                in_dims[sorted_layers_rowwise[-1]],
                in_dims[sorted_layers_rowwise[-1] + 1],
            )

            out_shapes = [w.shape[0] for w in weights]
            out_shapes_perm = np.asarray(out_shapes)[self.layer_order]
            out_dims = np.cumsum([0] + out_shapes_perm.squeeze().tolist())
            output_positions = np.arange(
                out_dims[sorted_layers_rowwise[-2]],
                out_dims[sorted_layers_rowwise[-2] + 1],
            )
        return blockmatrix_structure, input_positions, output_positions

    def _build_aoc_matrix(self) -> Tensor:
        if self.num_layers == 1:
            return self.weights[0]

        matrix = []
        for rows in self.blockmatrix_structure:
            row = []
            for entry in rows:
                if str(entry) == "nan":
                    row.append(0)
                elif str(entry) == "inf":
                    row.append(
                        torch.zeros(
                            self.input_dim,
                            self.output_dim,
                            device=self.weights[0].device,
                        )
                    )
                else:
                    row.append(self.weights[int(entry)])
            matrix.append(row)

        return blockmatrix(matrix)

    def build_aoc_bias(self) -> Tensor:
        """
        Builds the AOC bias vector for the feedforward model.
        """
        device = self.biases[0].device
        biases = list(self.biases)
        biases = self._fill_bias_with_zeros(biases)

        if self.num_layers == 1:
            return biases[0]

        # FIXME: SAME HERE, should be there but don't want this for now
        # if self.apply_tanh_to_layer[-1]:
        #     biases.append(torch.zeros(self.output_dim, device=device))

        biases_shifted = [torch.zeros(self.input_dim, device=device)] + biases
        aoc_bias = torch.cat(biases_shifted, dim=0).reshape(1, -1)
        return aoc_bias

    def get_tanh_indices(self) -> torch.BoolTensor:
        """
        Extracts indices of AOC vector to apply tanh to.
        """

        if self.num_layers == 1:
            return torch.BoolTensor(
                self.apply_tanh_to_layer * self.matrix_size[0]
            ).reshape(1, -1)

        output_lengths_shifted = [self.input_dim] + [
            shape[0] for shape in self.layer_shapes
        ]

        # Non-linearity is applied before matmul -> n-th non-linearity needs to act on (n + 1)-st blockentries
        apply_tanh_to_layer_shifted = [False] + self.apply_tanh_to_layer
        apply_tanh_to_index = []
        for l, apply_tanh in zip(output_lengths_shifted, apply_tanh_to_layer_shifted):
            apply_tanh_to_index.extend(l * [apply_tanh])
        apply_tanh_to_index = torch.BoolTensor(apply_tanh_to_index).reshape(1, -1)

        return apply_tanh_to_index

    def build_aoc_vector_from_input(self, x: Tensor) -> Tensor:
        """
        Pads the input vector to the dimension of the AOC matrix keeping the d-dimensional input in the first d components.
        """
        assert len(x.shape) == 2, "Input must be 2D (bs, dim)."
        if x.shape[1] < self.matrix_size[1]:
            padding = torch.zeros(x.shape[0], self.matrix_size[1], device=x.device)
            padding[:, self.input_positions] = x
            padding[:, self.output_positions] = x
            x = padding
        return x

    def get_output_from_aoc_vector(self, x: Tensor) -> Tensor:
        """
        Select components of AOC vector corresponding to the output of the multi-layer model.
        """
        assert len(x.shape) == 2, "Input must be 2D (bs, dim)."
        return x[:, self.output_positions]

    @staticmethod
    def _get_structure_from_aoc_components(
        aoc_matrix: Tensor,
        aoc_bias: Tensor,
        layer_shapes: List[Tuple[int, int]],
    ) -> Tuple[List[Tensor], List[Tensor]]:
        """
        Extracts weights and biases from AOC components.
        """
        # Remove batch dimensiona from bias
        aoc_bias = aoc_bias.squeeze()

        if len(layer_shapes) == 1:
            return [aoc_matrix], [aoc_bias]

        weights = []
        biases = []

        input_shape = layer_shapes[0][1]

        row = input_shape
        column = 0
        for shape in layer_shapes:
            weights.append(aoc_matrix[row : row + shape[0], column : column + shape[1]])
            biases.append(aoc_bias[row : row + shape[0]])
            row = row + shape[0]
            column = column + shape[1]

        return weights, biases


def get_structure_from_torch_model(
    model: Union[Module, Sequential],
) -> Tuple[List[Tensor], List[Union[Tensor, None]], List[bool]]:
    """
    Extracts weights, biases and non-linearities from a torch model.

    Args:
        model: torch.nn.Module or torch.nn.Sequential

    Returns:
        weights: List of torch tensors
        biases: List of torch tensors or Nones
        apply_tanh_to_layer: List of bools
    """

    # Allow same syntax for single layer models
    if len(list(model.children())) == 0:
        model = Sequential(model)

    layers = list(model.children())

    # Check that the model is a valid sequential model
    # try:
    #     model = model(torch.zeros([1, layers[0].in_features], device=model.device))
    # except Exception as e:
    #     raise ValueError(f"Model is not a valid sequential model. Error: {e}.") from e

    weights = []
    biases = []
    apply_tanh_to_layer = []
    layer_shapes = []
    for i, layer in enumerate(layers):
        if isinstance(layer, Linear):
            layer_shapes.append(layer.weight.shape)
            weights.append(layer.weight.data)
            biases.append(layer.bias.data if layer.bias is not None else None)
            if i < len(layers) - 1 and isinstance(layers[i + 1], Tanh):
                apply_tanh_to_layer.append(True)
            else:
                apply_tanh_to_layer.append(False)
        elif isinstance(layer, Tanh):
            if i == 0:
                raise ValueError("Tanh layer must not be the first layer.")
            continue
        else:
            raise ValueError(
                f"Only torch.nn.Linear amd Tanh layers are supported, got {layer} instead."
            )
    return weights, biases, apply_tanh_to_layer


def embed_bias_in_matrix(weights, biases):
    """
    Embedd bias into the weight matrix.
    Structure: [[W, b],
                [0, 1]]
    """
    if biases is None:
        return weights

    new_weights = []
    for weight, bias in zip(weights, biases):
        if bias is not None:
            new_weights.append(
                blockmatrix(
                    [
                        [weight, bias],
                        [torch.zeros(1, weight.shape[1]), torch.ones(1, 1)],
                    ]
                )
            )
        else:
            new_weights.append(weight)
    return new_weights
