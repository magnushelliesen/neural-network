from unittest.mock import patch

import numpy as np
import pytest

from neural_network.convolutional_neural_network import ConvolutionalNeuralNetwork
from neural_network.neural_network import NeuralNetwork


@pytest.mark.parametrize("method", ["train", "batch_train"])
def test_training_preprocesses_all_kernels(method):
    network = ConvolutionalNeuralNetwork(9, 2, 1, 1)
    network.kernels = [np.array([[1.0]]), np.array([[2.0]])]
    image = np.arange(1.0, 10.0).reshape(3, 3)
    target = np.array([1.0])

    with patch.object(NeuralNetwork, method) as parent_method:
        getattr(network, method)([(image, target)], 3)

    processed_data = parent_method.call_args.args[0]
    assert len(processed_data) == 1
    np.testing.assert_array_equal(
        processed_data[0][0], np.concatenate((image.flatten(), 2 * image.flatten()))
    )
    np.testing.assert_array_equal(processed_data[0][1], target)
    assert parent_method.call_args.args[1] == 3
