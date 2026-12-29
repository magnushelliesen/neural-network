"""
By: Magnus Kvåle Helliesen
"""

import numpy as np
import pandas as pd
from random import choices
from typing import List, Tuple, Iterator, Any
from numpy.typing import NDArray


class NeuralNetwork:
    """
    A simple neural network class with multiple hidden layers.
    """

    def __init__(
        self,
        dim_input: Tuple[int, int],
        dim_hidden: int,
        n_hidden: int,
        dim_output: int,
    ) -> None:
        """
        Initializes the neural network with given dimensions for input, hidden, and output layers.
        Randomly initializes weights and biases for each layer.

        Parameters
        ----------
        dim_input : Tuple[int, int]
            Dimensions of the input layer (rows, columns).
        dim_hidden : int
            Dimension of each hidden layer.
        n_hidden : int
            Number of hidden layers.
        dim_output : int
            Dimension of the output layer.
        """

        self._training = 0

        self._dim_flattened_input = dim_input[0] * dim_input[1]
        self._dim_input = dim_input
        self._dim_hidden = dim_hidden
        self._n_hidden = n_hidden
        self._dim_output = dim_output

        self._last_input: NDArray[np.float64] | None = None
        self._last_activations: Tuple[NDArray[np.float64], ...] | None = None

        # Setup weights and biases
        self._weights: Tuple[NDArray[np.float64], ...] = tuple()
        self._biases: Tuple[NDArray[np.float64], ...] = tuple()

        # Setup weights and biases from input layer to first hidden layer
        self._weights += (
            (np.random.rand(self.dim_hidden, self.dim_flattened_input) - 0.5)
            / self.dim_hidden,
        )
        self._biases += ((np.random.rand(self.dim_hidden) - 0.5) / self.dim_hidden,)

        # Setup weights and biases between hidden layers
        for _ in range(self.n_hidden - 1):
            self._weights += (
                (np.random.rand(self.dim_hidden, self.dim_hidden) - 0.5)
                / self.dim_hidden,
            )
            self._biases += ((np.random.rand(self.dim_hidden) - 0.5) / self.dim_hidden,)

        # Setup weights and biases from last hidden layer to output layer
        self._weights += (
            (np.random.rand(self.dim_output, self.dim_hidden) - 0.5) / self.dim_output,
        )
        self._biases += ((np.random.rand(self.dim_output) - 0.5) / self.dim_output,)

        # Storing initial weigths and biases
        self._weights0 = tuple(x.copy() for x in self._weights)
        self._biases0 = tuple(x.copy() for x in self._biases)

    @property
    def training(self) -> int:
        return self._training

    @property
    def dim_input(self) -> Tuple[int, int]:
        return self._dim_input

    @property
    def dim_flattened_input(self) -> int:
        return self._dim_flattened_input

    @property
    def dim_hidden(self) -> int:
        return self._dim_hidden

    @property
    def n_hidden(self) -> int:
        return self._n_hidden

    @property
    def dim_output(self) -> int:
        return self._dim_output

    @property
    def weights(self) -> Tuple[NDArray[np.float64], ...]:
        return self._weights

    @property
    def biases(self) -> Tuple[NDArray[np.float64], ...]:
        return self._biases

    @property
    def weights0(self) -> Tuple[NDArray[np.float64], ...]:
        return self._weights0

    @property
    def biases0(self) -> Tuple[NDArray[np.float64], ...]:
        return self._biases0

    @property
    def delta_weights(self) -> Tuple[NDArray[np.float64], ...]:
        return tuple(x - y for x, y in zip(self.weights, self.weights0))

    @property
    def delta_biases(self) -> Tuple[NDArray[np.float64], ...]:
        return tuple(x - y for x, y in zip(self.biases, self.biases0))

    @property
    def last_input(self) -> NDArray[np.float64] | None:
        return self._last_input

    @property
    def last_activations(self) -> Tuple[NDArray[np.float64], ...] | None:
        return self._last_activations

    def __repr__(self) -> str:
        return f"NeuralNetwork({self.dim_flattened_input}, {self.dim_hidden}, {self.n_hidden}, {self.dim_output})"

    #############################
    ### PREPROCESSING METHODS ###
    #############################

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

    #############################
    ### ACTIVATION FUNCTIONS ###
    #############################

    @staticmethod
    def _sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Sigmoid activation function.

        Parameters
        ----------
        x : numpy.ndarray
            Input array.

        Returns
        -------
        numpy.ndarray
            Output after applying the sigmoid function element-wise.
        """

        return 1 / (1 + np.exp(-x))

    @staticmethod
    def _relu(x: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        ReLU activation function.

        Parameters
        ----------
        x : numpy.ndarray
            Input array.

        Returns
        -------
        numpy.ndarray
            Output after applying the ReLU function element-wise.
        """

        return np.maximum(x, 0)

    @staticmethod
    def _softmax(x: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Softmax activation function.

        Parameters
        ----------
        x : numpy.ndarray
            Input array.

        Returns
        -------
        numpy.ndarray
            Output after applying the softmax function.
        """

        return np.exp(x) / np.exp(x).sum()

    ###########################
    ### FORWARD PROPAGATION ###
    ###########################

    def _activations(
        self, input: NDArray[np.float64]
    ) -> Tuple[NDArray[np.float64], ...]:
        """
        Calculates activations through the network layers.

        Parameters
        ----------
        input : numpy.ndarray
            Input array.

        Returns
        -------
        tuple
            Activations from each layer stored in a tuple.
        """

        if input.shape[0] != self.dim_flattened_input:
            raise IndexError(
                f"Input must have {self.dim_flattened_input} rows, not {input.shape[0]}"
            )
        if len(input.shape) != 1:
            raise IndexError("Input must be 1d array")

        x = input
        activations: Tuple[NDArray[np.float64], ...] = tuple()

        # Forwardpropagation
        for i, (weights, biases) in enumerate(zip(self.weights, self.biases)):
            if i == self.n_hidden:
                x = self._softmax(weights.dot(x) + biases)
            elif i == 0:
                x = self._relu(weights.dot(x) + biases)
            else:
                x = self._sigmoid(weights.dot(x) + biases)

            if all(np.isfinite(x)) is False:
                raise ValueError("Weights and biases give np.nan or np.inf")

            activations += (x,)

        self._last_input = input
        self._last_activations = activations

        return activations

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

        return self._activations(input)[-1]

    ###############################
    ### BACKPROPAGATION METHODS ###
    ###############################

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
        Trains the neural network using backpropagation.

        Parameters
        ----------
        data : list[list[numpy.ndarray, numpy.ndarray]]
            Training data pairs of input and target output.
        n : int
            Number of training iterations.
        step : float, optional
            Learning rate (default is 0.1).
        """

        if isinstance(data, (list, tuple)):
            random_data = choices(data, k=n)
        elif isinstance(
            data, pd.DataFrame
        ):  # pyright: ignore[reportUnnecessaryIsInstance]
            _ = data.sample(n=n, replace=True)
            raise RuntimeError("No support for dataframe yet")
        else:
            raise ValueError("Unsupported data type")

        weights = tuple(x.copy() for x in self.weights)
        biases = tuple(x.copy() for x in self.biases)

        for input, target in random_data:
            try:
                delta_weights, delta_biases = self.backpropagation(input, target, step)

                for weight, delta_weight in zip(self._weights, delta_weights):
                    weight += delta_weight

                for bias, delta_bias in zip(self._biases, delta_biases):
                    bias += delta_bias
            except ValueError:
                self._weights, self._biases = weights, biases
                print("Try reducing learning rate")
                return

        self._training += n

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
        Trains the neural network using backpropagation.

        Parameters
        ----------
        data : list[list[numpy.ndarray, numpy.ndarray]]
            Training data pairs of input and target output.
        n : int
            Number of training iterations.
        step : float, optional
            Learning rate (default is 0.1).
        """

        if isinstance(data, (list, tuple)):
            random_data_batches = self.batchify(choices(data, k=n), batch_size)
        elif isinstance(
            data, pd.DataFrame
        ):  # pyright: ignore[reportUnnecessaryIsInstance]
            _ = data.sample(n=n, replace=True)
            raise RuntimeError("No support for dataframe yet")
        else:
            raise ValueError("Unsupported data type")

        weights = tuple(x.copy() for x in self.weights)
        biases = tuple(x.copy() for x in self.biases)

        for random_data_batch in list(random_data_batches):

            delta_weights = tuple(np.zeros_like(x) for x in self.weights)
            delta_biases = tuple(np.zeros_like(x) for x in self.biases)

            for random_data in random_data_batch:
                input, target = random_data
                try:
                    delta_weights_update, delta_biases_update = self.backpropagation(
                        input, target, step
                    )

                    for delta_weight, delta_weight_update in zip(
                        delta_weights, delta_weights_update
                    ):
                        delta_weight += delta_weight_update

                    for delta_biase, delta_biase_update in zip(
                        delta_biases, delta_biases_update
                    ):
                        delta_biase += delta_biase_update

                except ValueError:
                    self._weights, self._biases = weights, biases
                    print("Try reducing learning rate")
                    return

            for weight, delta_weight in zip(self._weights, delta_weights):
                weight += delta_weight

            for bias, delta_bias in zip(self._biases, delta_biases):
                bias += delta_bias

        self._training += n

    @staticmethod
    def batchify(x: List[Any], n: int) -> Iterator[List[Any]]:
        for i in range(0, len(x), n):
            yield x[i : i + n]

    def backpropagation(
        self, input: NDArray[np.float64], target: NDArray[np.float64], step: float = 0.1
    ) -> Tuple[List[NDArray[np.float64]], List[NDArray[np.float64]]]:
        """
        Performs backpropagation to update weights and biases based on the input and target output.

        Parameters
        ----------
        input : numpy.ndarray
            Input array.
        target : numpy.ndarray
            Target output.
        step : float, optional
            Learning rate (default is 0.1).
        """

        activations = self._activations(input)
        delta_weights = [np.zeros_like(x) for x in self.weights]
        delta_biases = [np.zeros_like(x) for x in self.biases]

        # Backpropagation
        for i in reversed(range(self.n_hidden + 1)):
            if i == self.n_hidden:
                delta = activations[i] - target
                delta_weights[i] -= step * np.outer(delta, activations[i - 1])
            elif i == 0:
                delta = delta.dot(  # pyright: ignore[reportPossiblyUnboundVariable]
                    self.weights[i + 1]
                ).T * (activations[i] > 0)
                delta_weights[i] -= step * np.outer(delta, input)
            else:
                delta = (
                    delta.dot(  # pyright: ignore[reportPossiblyUnboundVariable]
                        self.weights[i + 1]
                    ).T
                    * activations[i]
                    * (1 - activations[i])
                )
                delta_weights[i] -= step * np.outer(delta, activations[i - 1])
            delta_biases[i] -= step * delta

        return delta_weights, delta_biases
