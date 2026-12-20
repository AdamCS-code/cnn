import numpy as np

from cnn.pool import MaxPool2D


def test_pool_values_and_backward_routing():
    layer = MaxPool2D(2)
    x = np.array([[[[1.0, 4.0, 0.0, 2.0],
                    [3.0, 2.0, 5.0, 1.0],
                    [7.0, 6.0, 8.0, 9.0],
                    [0.0, 1.0, 2.0, 3.0]]]])
    y, cache = layer.forward(x)
    np.testing.assert_array_equal(y, [[[[4.0, 5.0], [7.0, 9.0]]]])
    dx = layer.backward(np.ones_like(y), cache)
    assert np.count_nonzero(dx) == 4
    assert dx[0, 0, 0, 1] == 1 and dx[0, 0, 1, 2] == 1


def test_discards_incomplete_edge():
    y, _ = MaxPool2D(2).forward(np.ones((1, 1, 3, 3)))
    assert y.shape == (1, 1, 1, 1)
