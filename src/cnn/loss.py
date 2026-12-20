"""Classification loss helpers."""

import numpy as np

from .activations import softmax


def softmax_cross_entropy(logits, labels):
    """Return (mean_loss, dlogits) for integer class labels.

    logits has shape (batch, classes); labels has shape (batch,). The returned
    gradient is with respect to the input logits and includes the batch mean.
    """
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    if logits.ndim != 2 or labels.shape != (logits.shape[0],):
        raise ValueError("logits must be (batch, classes) and labels (batch,)")
    n = logits.shape[0]
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    rows = np.arange(n)
    loss = -np.mean(log_probs[rows, labels])
    dlogits = softmax(logits)
    dlogits[rows, labels] -= 1.0
    return loss, dlogits / n
