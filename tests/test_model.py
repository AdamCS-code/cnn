import numpy as np

from cnn.model import SmallCNN


def test_small_cnn_forward_backward_shapes():
    model = SmallCNN(1, (8, 8), 3, filters=2, kernel_size=3, pool_size=2)
    x = np.ones((4, 1, 8, 8))
    logits, cache = model.forward(x)
    assert logits.shape == (4, 3)
    dx, grads = model.backward(np.ones_like(logits), cache)
    assert dx.shape == x.shape
    assert set(grads) == {"conv_W", "conv_b", "dense_W", "dense_b"}
