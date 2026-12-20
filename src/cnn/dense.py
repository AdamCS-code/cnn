"""A fully-connected affine layer."""

import numpy as np


class Dense:
    def __init__(self, in_features, out_features, seed=0):
        if min(in_features, out_features) <= 0:
            raise ValueError("feature counts must be positive")
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, np.sqrt(2.0 / in_features), (in_features, out_features))
        self.b = np.zeros(out_features, dtype=np.float64)

    def forward(self, x):
        """Compute x @ W + b for x shaped (batch, in_features)."""
        # TODO: validate shape; return output and an input cache.
        raise NotImplementedError

    def backward(self, dout, cache):
        """Return (dx, grads), with grads keys 'W' and 'b'."""
        # TODO: derive the affine layer gradients.
        raise NotImplementedError
