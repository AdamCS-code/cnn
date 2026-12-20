"""Activation functions for the CNN challenge."""

import numpy as np


def relu(x):
    """Elementwise max(x, 0)."""
    return np.maximum(np.asarray(x, dtype=np.float64), 0.0)


def softmax(logits):
    """Stable row-wise softmax for logits shaped (batch, classes)."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)
