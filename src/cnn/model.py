"""A small CNN assembled from the challenge's individual layers."""

from .activations import relu
from .conv import Conv2D
from .dense import Dense
from .pool import MaxPool2D


class SmallCNN:
    """One conv-ReLU-pool block followed by a linear classifier.

    Input is (batch, channels, height, width). Convolution is valid, and
    pooling discards incomplete edge windows.
    """

    def __init__(self, in_channels, image_size, num_classes, filters=4,
                 kernel_size=3, pool_size=2, seed=0):
        self.conv = Conv2D(in_channels, filters, kernel_size, seed)
        self.pool = MaxPool2D(pool_size)
        kh, kw = self.conv.kernel_size
        pooled_h = (image_size[0] - kh + 1) // pool_size
        pooled_w = (image_size[1] - kw + 1) // pool_size
        if min(pooled_h, pooled_w) <= 0:
            raise ValueError("image must be large enough for convolution and pooling")
        self.dense = Dense(filters * pooled_h * pooled_w, num_classes, seed + 1)

    def forward(self, x):
        """Return (class_logits, cache). Implement layer calls in order."""
        conv_out, conv_cache = self.conv.forward(x)
        activated = relu(conv_out)
        pooled, pool_cache = self.pool.forward(activated)
        flat = pooled.reshape(pooled.shape[0], -1)
        logits, dense_cache = self.dense.forward(flat)
        cache = (conv_cache, conv_out, pool_cache, pooled.shape, dense_cache)
        return logits, cache

    def backward(self, dlogits, cache):
        """Return (dx, grads) with keys conv_W, conv_b, dense_W, dense_b."""
        conv_cache, conv_out, pool_cache, pooled_shape, dense_cache = cache
        dflat, dense_grads = self.dense.backward(dlogits, dense_cache)
        dpooled = dflat.reshape(pooled_shape)
        dactivated = self.pool.backward(dpooled, pool_cache)
        dconv_out = dactivated * (conv_out > 0)
        dx, conv_grads = self.conv.backward(dconv_out, conv_cache)
        grads = {
            "conv_W": conv_grads["W"],
            "conv_b": conv_grads["b"],
            "dense_W": dense_grads["W"],
            "dense_b": dense_grads["b"],
        }
        return dx, grads
