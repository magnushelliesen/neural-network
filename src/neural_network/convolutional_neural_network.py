"""
By: Magnus Kvåle Helliesen
"""

from .neural_network import NeuralNetwork
from .kernels import Kernels

import numpy as np
import pandas as pd
from typing import List, Tuple
from numpy.typing import NDArray


class ConvolutionalNeuralNetwork(NeuralNetwork):
    def __init__(
        self, dim_raw_input: int, dim_hidden: int, n_hidden: int, dim_output: int
    ):

        self.dim_raw_input = dim_raw_input
        self.kernels = [
            Kernels.identity,
            Kernels.sharpen,
            Kernels.strong_sharpen,
            Kernels.emboss,
            Kernels.laplacian_4,
            Kernels.laplacian_8,
            Kernels.sobel_x,
            Kernels.sobel_y,
            Kernels.prewitt_x,
            Kernels.prewitt_y,
            Kernels.scharr_x,
            Kernels.scharr_y,
        ]
        super().__init__(
            len(self.kernels) * dim_raw_input**2, dim_hidden, n_hidden, dim_output
        )

        self._last_pre_processed_input: Tuple[NDArray[np.float64], ...] | None = None

    @property
    def last_pre_processed_input(self) -> Tuple[NDArray[np.float64], ...] | None:
        return self._last_pre_processed_input

    @staticmethod
    def _convolve(
        input: NDArray[np.float64], kernel: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        input_height, input_width = input.shape
        kernel_height, kernel_width = kernel.shape
        output_height = input_height - kernel_height + 1
        output_width = input_width - kernel_width + 1
        output = np.zeros((output_height, output_width))

        for i in range(output_height):
            for j in range(output_width):
                output[i, j] = np.sum(
                    input[i : i + kernel_height, j : j + kernel_width] * kernel
                )

        return output

    @staticmethod
    def _de_mean(input: NDArray[np.float64]) -> NDArray[np.float64]:
        return input - np.mean(input)

    @staticmethod
    def _resize_matrix(
        input: NDArray[np.float64], n: int, m: int
    ) -> NDArray[np.float64]:
        """Resize a matrix to (n, m) using area-weighted averaging."""
        if n <= 0 or m <= 0 or input.size == 0:
            raise ValueError("Input and target dimensions must be positive")

        if input.shape == (n, m):
            return input

        def axis_weights(source_size: int, target_size: int) -> NDArray[np.float64]:
            source_starts = np.arange(source_size, dtype=np.float64)
            target_edges = np.linspace(0, source_size, target_size + 1)
            overlap = np.minimum(
                target_edges[1:, None], source_starts + 1
            ) - np.maximum(target_edges[:-1, None], source_starts)
            return np.maximum(overlap, 0) / np.diff(target_edges)[:, None]

        row_weights = axis_weights(input.shape[0], n)
        column_weights = axis_weights(input.shape[1], m)
        return row_weights @ input @ column_weights.T

    @staticmethod
    def _center_matrix(input: NDArray[np.float64]) -> NDArray[np.float64]:
        if input.size == 0:
            raise ValueError("Cannot center an empty matrix")

        varying = np.zeros(input.shape, dtype=bool)
        vertical_changes = input[1:, :] != input[:-1, :]
        horizontal_changes = input[:, 1:] != input[:, :-1]
        varying[1:, :] |= vertical_changes
        varying[:-1, :] |= vertical_changes
        varying[:, 1:] |= horizontal_changes
        varying[:, :-1] |= horizontal_changes
        coordinates = np.argwhere(varying)

        if coordinates.size == 0:
            return input[:1, :1].copy()

        min_row, min_col = coordinates.min(axis=0)
        max_row, max_col = coordinates.max(axis=0)
        side_length = max(max_row - min_row + 1, max_col - min_col + 1)
        height = min(side_length, input.shape[0])
        width = min(side_length, input.shape[1])
        start_row = max(
            0, min((min_row + max_row - height + 1) // 2, input.shape[0] - height)
        )
        start_col = max(
            0, min((min_col + max_col - width + 1) // 2, input.shape[1] - width)
        )
        cropped = input[start_row : start_row + height, start_col : start_col + width]
        row_padding = side_length - height
        col_padding = side_length - width
        if row_padding == 0 and col_padding == 0:
            return cropped
        return np.pad(
            cropped,
            (
                (row_padding // 2, row_padding - row_padding // 2),
                (col_padding // 2, col_padding - col_padding // 2),
            ),
            mode="edge",
        )

    def _pre_process_input(
        self, input: NDArray[np.float64], kernel: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        centered = self._center_matrix(
            self._resize_matrix(
                self._relu(self._de_mean(self._convolve(input, kernel))),
                self.dim_raw_input,
                self.dim_raw_input,
            )
        )
        padding = self.dim_raw_input - centered.shape[0]
        if padding == 0:
            return centered
        before = padding // 2
        after = padding - before
        return np.pad(centered, ((before, after), (before, after)), mode="edge")

    def predict(
        self, input: np.ndarray[Tuple[int], np.dtype[np.float64]]
    ) -> np.ndarray[Tuple[int], np.dtype[np.float64]]:
        """
        Predicts the output for a given input using the neural network.

        Parameters
        ----------
        input : numpy.ndarray
            Input array.

        Returns
        -------
        numpy.ndarray
            Predicted output.
        """

        self._last_pre_processed_input = None
        pre_processes_input: Tuple[NDArray[np.float64], ...] = ()
        pre_processed_flattened_input: Tuple[NDArray[np.float64], ...] = ()

        for kernel in self.kernels:
            pre_processes_input += (self._pre_process_input(input, kernel),)
            pre_processed_flattened_input += (pre_processes_input[-1].flatten(),)

        self._last_pre_processed_input = pre_processes_input
        return self._activations(np.concatenate(pre_processed_flattened_input))[-1]

    def _pre_process_data(
        self,
        data: (
            List[Tuple[NDArray[np.float64], NDArray[np.float64]]]
            | Tuple[Tuple[NDArray[np.float64], NDArray[np.float64]]]
        ),
    ) -> List[Tuple[NDArray[np.float64], NDArray[np.float64]]]:
        pre_processed_flattened_data: List[
            Tuple[NDArray[np.float64], NDArray[np.float64]]
        ] = []

        for input, target in data:
            pre_processed_flattened_input: Tuple[NDArray[np.float64], ...] = ()
            for kernel in self.kernels:
                pre_processed_flattened_input += (
                    self._pre_process_input(input, kernel).flatten(),
                )
            pre_processed_flattened_data.append(
                (np.concatenate(pre_processed_flattened_input), target)
            )

        return pre_processed_flattened_data

    def train(
        self,
        data: (
            List[Tuple[NDArray[np.float64], NDArray[np.float64]]]
            | Tuple[Tuple[NDArray[np.float64], NDArray[np.float64]]]
            | pd.DataFrame
        ),
        n: int,
        step: float = 0.1,
    ) -> None:
        """
        Trains the convolutional neural network.

        Parameters
        ----------
        data : list[list[numpy.ndarray, numpy.ndarray]]
            Training data pairs of input and target output.
        n : int
            Number of training iterations.
        batch_size : int, optional
            Size of each training batch (default is 10).
        step : float, optional
            Learning rate (default is 0.1).
        """

        if isinstance(data, pd.DataFrame):
            _ = data.sample(n=n, replace=True)
            raise RuntimeError("No support for dataframe yet")

        if isinstance(
            data, (list, tuple)
        ):  # pyright: ignore[reportUnnecessaryIsInstance]
            pre_processed_flattened_data = self._pre_process_data(data)
        else:
            raise ValueError("Unsupported data type")

        super().train(pre_processed_flattened_data, n, step)

    def batch_train(
        self,
        data: (
            List[Tuple[NDArray[np.float64], NDArray[np.float64]]]
            | Tuple[Tuple[NDArray[np.float64], NDArray[np.float64]]]
            | pd.DataFrame
        ),
        n: int,
        batch_size: int = 10,
        step: float = 0.1,
    ) -> None:
        """
        Trains the convolutional neural network using mini-batches.

        Parameters
        ----------
        data : list[list[numpy.ndarray, numpy.ndarray]]
            Training data pairs of input and target output.
        n : int
            Number of training iterations.
        batch_size : int, optional
            Size of each training batch (default is 10).
        step : float, optional
            Learning rate (default is 0.1).
        """

        if isinstance(data, pd.DataFrame):
            _ = data.sample(n=n, replace=True)
            raise RuntimeError("No support for dataframe yet")

        if isinstance(
            data, (list, tuple)
        ):  # pyright: ignore[reportUnnecessaryIsInstance]
            pre_processed_flattened_data = self._pre_process_data(data)
        else:
            raise ValueError("Unsupported data type")

        super().batch_train(pre_processed_flattened_data, n, batch_size, step)
