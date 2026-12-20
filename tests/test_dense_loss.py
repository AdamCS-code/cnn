import numpy as np

from cnn.dense import Dense
from cnn.loss import softmax_cross_entropy


def test_dense_forward_backward_shapes():
    layer = Dense(4, 3, seed=2)
    x = np.ones((5, 4))
    y, cache = layer.forward(x)
    dx, grads = layer.backward(np.ones_like(y), cache)
    assert y.shape == (5, 3) and dx.shape == x.shape
    assert grads["W"].shape == layer.W.shape


def test_cross_entropy_and_gradient():
    logits = np.array([[3.0, 0.0, -1.0], [0.0, 2.0, 1.0]])
    loss, grad = softmax_cross_entropy(logits, np.array([0, 2]))
    assert np.isfinite(loss) and loss > 0
    assert grad.shape == logits.shape
    np.testing.assert_allclose(grad.sum(axis=1), 0.0, atol=1e-14)
