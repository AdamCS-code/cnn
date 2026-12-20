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
        # TODO:
        # - Validate rank and input channel count.
        # - Allocate output with the valid-convolution dimensions.
        # - For each output location, multiply each input patch by its filter,
        #   sum over channels and kernel axes, and add that output channel's bias.
        # - Cache x for backward. Do not modify x.
        raise NotImplementedError

    def backward(self, dout, cache):
        """Return (dx, grads), where grads has keys 'W' and 'b'."""
        # TODO: distribute each output derivative to its input patch and filter;
        # accumulate overlapping contributions to dx, dW, and db.
        raise NotImplementedError
