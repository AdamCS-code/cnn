"""Centered finite differences independently check analytical gradients."""
import numpy as np

from cnn.conv import Conv2D
from cnn.dense import Dense
from cnn.loss import softmax_cross_entropy


def _check_parameter(layer, x, upstream, name, atol=2e-6):
    y, cache = layer.forward(x)
    _, grads = layer.backward(upstream, cache)
    param = getattr(layer, name)
    eps = 1e-6
    for index in np.ndindex(param.shape):
        original = param[index]
        param[index] = original + eps
        plus = np.sum(layer.forward(x)[0] * upstream)
        param[index] = original - eps
        minus = np.sum(layer.forward(x)[0] * upstream)
        param[index] = original
        numeric = (plus - minus) / (2 * eps)
        np.testing.assert_allclose(grads[name][index], numeric, rtol=2e-4, atol=atol)


def test_convolution_parameter_gradients():
    layer = Conv2D(1, 2, 2, seed=4)
    x = np.arange(9.0).reshape(1, 1, 3, 3) / 10
    upstream = np.arange(8.0).reshape(1, 2, 2, 2) / 7
    _check_parameter(layer, x, upstream, "W")
    _check_parameter(layer, x, upstream, "b")


def test_dense_parameter_gradients():
    layer = Dense(2, 3, seed=8)
    x = np.array([[0.3, -0.2]])
    upstream = np.array([[0.4, -0.5, 0.1]])
    _check_parameter(layer, x, upstream, "W")
    _check_parameter(layer, x, upstream, "b")


def test_cross_entropy_gradient_finite_difference():
    logits = np.array([[0.4, -0.1, 0.7]])
    loss, grad = softmax_cross_entropy(logits, np.array([1]))
    eps = 1e-6
    for index in np.ndindex(logits.shape):
        logits[index] += eps
        plus = softmax_cross_entropy(logits, np.array([1]))[0]
        logits[index] -= 2 * eps
        minus = softmax_cross_entropy(logits, np.array([1]))[0]
        logits[index] += eps
        np.testing.assert_allclose(grad[index], (plus - minus) / (2 * eps), atol=2e-6)
