# Build a CNN from scratch

Implement a small convolutional neural network using only Python and NumPy.
This is a challenge scaffold: functions marked TODO are yours to implement.

## Setup and run

```bash
cd /Users/adam/Documents/project/cnn-implementation
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
```

Tests are expected to fail until you implement the TODOs. Work in this order:

1. Stable ReLU and softmax.
2. Valid, stride-1 convolution forward pass.
3. Convolution backward pass.
4. Non-overlapping max-pooling forward and backward.
5. Flatten and fully-connected layer.
6. Compose the layers into a small CNN.
7. Cross-entropy loss and a tiny learning task.

## Project layout

```text
src/cnn/
  activations.py   ReLU and softmax
  conv.py          Naive convolution, forward and backward
  pool.py          Max-pooling, forward and backward
  dense.py         Fully-connected layer and backward
  loss.py          Softmax cross-entropy
  model.py         Conv -> ReLU -> pool -> flatten -> classifier
tests/
  test_activations.py
  test_conv.py
  test_pool.py
  test_dense_loss.py
  test_gradients.py
  test_learning.py
```

## Tensor conventions

Images and feature maps are channels-first:

- Input: `(batch, in_channels, height, width)`
- Filters: `(out_channels, in_channels, kernel_height, kernel_width)`
- Convolution output: `(batch, out_channels, out_height, out_width)`
- Convolution is valid (no padding) and has stride 1.
- Pooling is non-overlapping, with a square window and stride equal to window size.
- Dense inputs are batches of vectors: `(batch, features)`.

Convolution here is the common deep-learning cross-correlation operation: do
not flip the filter. Use explicit loops initially; optimize only after tests
pass. Keep calculations in float64 for gradient checks. No autodiff or deep
learning libraries. Finite differences are allowed in tests only.

## Verification

Tests cover hand-checkable outputs, shape and boundary cases, and analytical
gradients compared against centered finite differences. The final test asks the
network to memorize a tiny synthetic dataset. These checks provide useful
evidence of correctness, not a formal proof.
