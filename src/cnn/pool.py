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
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 4:
            raise ValueError("input must have shape (N, C, H, W)")
        n, c, h, w = x.shape
        p = self.pool_size
        oh, ow = h // p, w // p
        if oh == 0 or ow == 0:
            raise ValueError("spatial dimensions must be at least pool_size")
        windows = (x[:, :, :oh * p, :ow * p]
                   .reshape(n, c, oh, p, ow, p)
                   .transpose(0, 1, 2, 4, 3, 5)
                   .reshape(n, c, oh, ow, p * p))
        # Ties go to the first maximum in row-major window order.
        argmax = np.argmax(windows, axis=-1)
        out = np.take_along_axis(windows, argmax[..., None], axis=-1)[..., 0]
        return out, (x.shape, argmax)

    def backward(self, dout, cache):
        """Return dx by sending each pooled gradient to its cached maximum."""
        x_shape, argmax = cache
        n, c, h, w = x_shape
        p = self.pool_size
        oh, ow = argmax.shape[2:]
        windows = np.zeros((n, c, oh, ow, p * p), dtype=np.float64)
        np.put_along_axis(windows, argmax[..., None], np.asarray(dout, dtype=np.float64)[..., None], axis=-1)
        dx = np.zeros(x_shape, dtype=np.float64)
        dx[:, :, :oh * p, :ow * p] = (windows
                                      .reshape(n, c, oh, ow, p, p)
                                      .transpose(0, 1, 2, 4, 3, 5)
                                      .reshape(n, c, oh * p, ow * p))
        return dx
