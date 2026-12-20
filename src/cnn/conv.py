"""Valid, stride-1 2D convolution (cross-correlation)."""

import numpy as np


class Conv2D:
    """Channels-first convolution with a learnable bias per output channel."""

    def __init__(self, in_channels, out_channels, kernel_size, seed=0):
        kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        if min(in_channels, out_channels, kh, kw) <= 0:
            raise ValueError("channel counts and kernel dimensions must be positive")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kh, kw)
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / (in_channels * kh * kw))
        self.W = rng.normal(0.0, scale, (out_channels, in_channels, kh, kw))
        self.b = np.zeros(out_channels, dtype=np.float64)

    def forward(self, x):
        """Return (feature_maps, cache).

        Input x is (N, Cin, H, W). Output is
        (N, Cout, H-kh+1, W-kw+1). No padding, unit stride, no filter flip.
        """
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 4:
            raise ValueError("input must have shape (N, Cin, H, W)")
        n, c, h, w = x.shape
        if c != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input channels, got {c}")
        kh, kw = self.kernel_size
        oh, ow = h - kh + 1, w - kw + 1
        if oh <= 0 or ow <= 0:
            raise ValueError("input is smaller than the kernel")
        out = np.empty((n, self.out_channels, oh, ow), dtype=np.float64)
        for i in range(oh):
            for j in range(ow):
                patch = x[:, :, i:i + kh, j:j + kw]  # (N, Cin, kh, kw)
                out[:, :, i, j] = np.tensordot(patch, self.W, axes=([1, 2, 3], [1, 2, 3]))
        out += self.b[None, :, None, None]
        return out, x

    def backward(self, dout, cache):
        """Return (dx, grads), where grads has keys 'W' and 'b'."""
        x = cache
        dout = np.asarray(dout, dtype=np.float64)
        kh, kw = self.kernel_size
        _, _, oh, ow = dout.shape
        dx = np.zeros_like(x)
        dW = np.zeros_like(self.W)
        db = dout.sum(axis=(0, 2, 3))
        for i in range(oh):
            for j in range(ow):
                g = dout[:, :, i, j]  # (N, Cout)
                patch = x[:, :, i:i + kh, j:j + kw]  # (N, Cin, kh, kw)
                dW += np.tensordot(g, patch, axes=([0], [0]))
                dx[:, :, i:i + kh, j:j + kw] += np.tensordot(g, self.W, axes=([1], [0]))
        return dx, {"W": dW, "b": db}
