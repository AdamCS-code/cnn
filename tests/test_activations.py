import numpy as np

from cnn.activations import relu, softmax


def test_relu_values_and_does_not_mutate_input():
    x = np.array([-2.0, 0.0, 3.0])
    actual = relu(x)
    np.testing.assert_array_equal(actual, [0.0, 0.0, 3.0])
    np.testing.assert_array_equal(x, [-2.0, 0.0, 3.0])


def test_softmax_is_stable_and_rows_sum_to_one():
    p = softmax(np.array([[1000.0, 1001.0], [-1000.0, -1001.0]]))
    assert np.all(np.isfinite(p))
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    assert np.all(p >= 0)
