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
    def _shrink_matrix(
        input: NDArray[np.float64], n: int, m: int
    ) -> NDArray[np.float64]:
        """
        Function that maps one matrix input of shape (N, M) to another matrix of shape (n, m)
        """

        N, M = input.shape

        if N == n and M == m:
            return input

        # Get number of rows and columns to remove
        N_div_n, N_mod_n = divmod(N, n)
        M_div_m, M_mod_m = divmod(M, m)

        # Determine how many to the left/right/top/bottom
        N_mod_n_div_2, N_mod_n_mod_2 = divmod(N_mod_n, 2)
        M_mod_m_div_2, M_mod_m_mod_2 = divmod(M_mod_m, 2)

        remove_t = N_mod_n_div_2
        remove_b = N_mod_n_div_2 + N_mod_n_mod_2
        remove_l = M_mod_m_div_2
        remove_r = M_mod_m_div_2 + M_mod_m_mod_2

        # Return P'XQ
        return np.repeat(np.eye(n), N_div_n, axis=0).T.dot(
            input[remove_t : N - remove_b, remove_l : M - remove_r]
        ).dot(np.repeat(np.eye(m), M_div_m, axis=0)) / (N_div_n * M_div_m)

    @staticmethod
    def _center_matrix(input: NDArray[np.float64]) -> NDArray[np.float64]:
        # Get the coordinates of all non-white elements
        non_zero_coords = np.argwhere(input != 255)

        if non_zero_coords.size == 0:
            return np.zeros_like(
                input
            )  # Return a blank array if no non-white elements exist

        # Get the bounds of the non-white area
        min_row, min_col = non_zero_coords.min(axis=0)
        max_row, max_col = non_zero_coords.max(axis=0)

        # Determine the side length of the smallest square that can encompass all non-white elements
        side_length = max(max_row - min_row, max_col - min_col) + 1

        # Calculate the square subarray bounds
        start_row = (min_row + max_row) // 2 - side_length // 2
        start_col = (min_col + max_col) // 2 - side_length // 2
        end_row = start_row + side_length
        end_col = start_col + side_length

        # Extract the cropped square, ensuring it does not exceed the original array dimensions
        cropped = input[
            max(0, start_row) : min(end_row, input.shape[0]),
            max(0, start_col) : min(end_col, input.shape[1]),
        ]

        # Create a blank square array with the smallest required dimensions
        centered = np.full((side_length, side_length), 255, dtype=input.dtype)

        # Calculate offsets to place the cropped image in the center of the blank square
        offset_row = (side_length - cropped.shape[0]) // 2
        offset_col = (side_length - cropped.shape[1]) // 2

        # Place the cropped square in the center of the new square
        centered[
            offset_row : offset_row + cropped.shape[0],
            offset_col : offset_col + cropped.shape[1],
        ] = cropped

        return centered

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
            pre_processes_input += (
                self._center_matrix(
                    self._shrink_matrix(
                        self._relu(self._convolve(input, kernel)),
                        self.dim_raw_input,
                        self.dim_raw_input,
                    )
                ),
            )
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
                    self._center_matrix(
                        self._shrink_matrix(
                            self._relu(self._convolve(input, kernel)),
                            self.dim_raw_input,
                            self.dim_raw_input,
                        )
                    ).flatten(),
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
