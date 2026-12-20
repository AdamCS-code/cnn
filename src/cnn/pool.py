"""Non-overlapping max-pooling."""

import numpy as np


class MaxPool2D:
    def __init__(self, pool_size=2):
        if pool_size <= 0:
            raise ValueError("pool_size must be positive")
        self.pool_size = pool_size

    def forward(self, x):
        """Pool each (pool_size, pool_size) window; discard incomplete edges.

        Input/output are channels-first. Cache enough information to route
        gradients only to the winning input element in every window.
        """
        # TODO: validate rank and spatial dimensions; compute maxima and cache
        # argmax locations (define a consistent tie-breaking rule).
        raise NotImplementedError

    def backward(self, dout, cache):
        """Return dx by sending each pooled gradient to its cached maximum."""
        # TODO: initialize zeros with the original input shape and scatter.
        raise NotImplementedError
