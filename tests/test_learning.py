"""Train a tiny dense classifier as an end-to-end gradient check."""
import numpy as np

from cnn.dense import Dense
from cnn.loss import softmax_cross_entropy


def test_dense_classifier_can_memorize_tiny_dataset():
    x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0]])
    labels = np.array([0, 1, 0, 1])
    layer = Dense(2, 2, seed=3)
    for _ in range(250):
        logits, cache = layer.forward(x)
        _, dlogits = softmax_cross_entropy(logits, labels)
        dx, grads = layer.backward(dlogits, cache)
        layer.W -= 0.2 * grads["W"]
        layer.b -= 0.2 * grads["b"]
    logits, _ = layer.forward(x)
    assert np.mean(np.argmax(logits, axis=1) == labels) == 1.0
