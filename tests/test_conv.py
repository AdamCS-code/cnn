import numpy as np
import pytest

from cnn.conv import Conv2D


def test_one_filter_hand_computed_cross_correlation():
    layer = Conv2D(1, 1, 2)
    layer.W[...] = [[[[1.0, 0.0], [0.0, -1.0]]]]
    layer.b[...] = 0.5
    x = np.array([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]]])
    y, _ = layer.forward(x)
    assert y.shape == (1, 1, 2, 2)
    np.testing.assert_allclose(y, [[[[-3.5, -3.5], [-3.5, -3.5]]]])


def test_multiple_channels_and_validation():
    layer = Conv2D(2, 3, (2, 1))
    y, _ = layer.forward(np.ones((4, 2, 5, 3)))
    assert y.shape == (4, 3, 4, 3)
    with pytest.raises(ValueError):
        layer.forward(np.ones((1, 1, 5, 3)))


def test_backward_shapes():
    layer = Conv2D(2, 3, 2, seed=1)
    x = np.ones((2, 2, 4, 5))
    y, cache = layer.forward(x)
    dx, grads = layer.backward(np.ones_like(y), cache)
    assert dx.shape == x.shape
    assert grads["W"].shape == layer.W.shape
    assert grads["b"].shape == layer.b.shape
