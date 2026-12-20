"""Activation functions for the CNN challenge."""

import numpy as np


def relu(x):
    """Elementwise max(x, 0)."""
    # TODO: implement without mutating x.
    raise NotImplementedError


def softmax(logits):
    """Stable row-wise softmax for logits shaped (batch, classes)."""
    # TODO: subtract each row's maximum before exponentiating.
    raise NotImplementedError
