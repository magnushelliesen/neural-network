from unittest.mock import patch

import numpy as np
import pytest

from neural_network.convolutional_neural_network import ConvolutionalNeuralNetwork
from neural_network.neural_network import NeuralNetwork


def test_resize_matrix_enlarges():
    image = np.array([[1.0, 2.0], [3.0, 4.0]])

    np.testing.assert_array_equal(
        ConvolutionalNeuralNetwork._resize_matrix(image, 4, 4),
        np.repeat(np.repeat(image, 2, axis=0), 2, axis=1),
    )


def test_resize_matrix_reduces_without_dropping_edges():
    image = np.arange(9.0).reshape(3, 3)

    np.testing.assert_allclose(
        ConvolutionalNeuralNetwork._resize_matrix(image, 2, 2),
        [[4 / 3, 8 / 3], [16 / 3, 20 / 3]],
    )


def test_resize_matrix_handles_mixed_directions():
    image = np.array([[1.0, 3.0], [3.0, 5.0]])

    np.testing.assert_array_equal(
        ConvolutionalNeuralNetwork._resize_matrix(image, 1, 4), [[2, 2, 4, 4]]
    )


@pytest.mark.parametrize("shape", [(0, 1), (1, 0), (-1, 2)])
def test_resize_matrix_rejects_invalid_target(shape):
    with pytest.raises(ValueError, match="positive"):
        ConvolutionalNeuralNetwork._resize_matrix(np.ones((2, 2)), *shape)


def test_resize_matrix_rejects_empty_input():
    with pytest.raises(ValueError, match="positive"):
        ConvolutionalNeuralNetwork._resize_matrix(np.empty((0, 2)), 1, 1)


def test_center_matrix_trims_uniform_margins():
    image = np.full((7, 7), 12.0)
    image[3, 3] = 4.0
    expected = np.full((3, 3), 12.0)
    expected[1, 1] = 4.0

    np.testing.assert_array_equal(
        ConvolutionalNeuralNetwork._center_matrix(image), expected
    )


def test_center_matrix_preserves_even_sized_variation():
    image = np.array([[1.0, 2.0], [3.0, 4.0]])

    np.testing.assert_array_equal(
        ConvolutionalNeuralNetwork._center_matrix(image), image
    )


def test_center_matrix_uniform_input():
    image = np.full((3, 4), 7.0)

    np.testing.assert_array_equal(
        ConvolutionalNeuralNetwork._center_matrix(image), [[7.0]]
    )


def test_center_matrix_uses_existing_pixels_before_padding():
    image = np.tile([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], (7, 1))

    np.testing.assert_array_equal(
        ConvolutionalNeuralNetwork._center_matrix(image), image
    )


def test_center_matrix_pads_when_input_is_too_narrow():
    image = np.tile([1.0, 2.0, 3.0, 4.0, 5.0], (3, 1))

    expected = np.tile(image[0], (5, 1))
    np.testing.assert_array_equal(
        ConvolutionalNeuralNetwork._center_matrix(image), expected
    )


def test_preprocessing_keeps_feature_dimensions():
    network = ConvolutionalNeuralNetwork(3, 2, 1, 1)
    image = np.ones((5, 5))
    target = np.array([1.0])

    processed_data = network._pre_process_data([(image, target)])
    assert processed_data[0][0].shape == (network.dim_input,)
    assert network.predict(image).shape == (1,)


@pytest.mark.parametrize("method", ["train", "batch_train"])
def test_training_preprocesses_all_kernels(method):
    network = ConvolutionalNeuralNetwork(3, 2, 1, 1)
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
