"""Classification loss helpers."""

import numpy as np

from .activations import softmax


def softmax_cross_entropy(logits, labels):
    """Return (mean_loss, dlogits) for integer class labels.

    logits has shape (batch, classes); labels has shape (batch,). The returned
    gradient is with respect to the input logits and includes the batch mean.
    """
    # TODO: use stable softmax/log-sum-exp; avoid taking log(0).
    # dlogits should be softmax probabilities minus one-hot labels, divided by N.
    raise NotImplementedError
