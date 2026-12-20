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
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.W.shape[0]:
            raise ValueError(f"input must have shape (batch, {self.W.shape[0]})")
        return x @ self.W + self.b, x

    def backward(self, dout, cache):
        """Return (dx, grads), with grads keys 'W' and 'b'."""
        x = cache
        dout = np.asarray(dout, dtype=np.float64)
        return dout @ self.W.T, {"W": x.T @ dout, "b": dout.sum(axis=0)}
