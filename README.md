# Micrograd

A from-scratch implementation of a scalar-valued autograd engine and a small neural network library on top of it. Inspired by [Andrej Karpathy's micrograd](https://github.com/karpathy/micrograd).

## What's in here

### Autograd Engine (`Value` class)

A `Value` object wraps a scalar and tracks the computation graph so gradients can be computed automatically via backpropagation. Supported operations:

- Addition, subtraction, multiplication, division, power
- `tanh` and `exp` activations
- `backward()` — runs reverse-mode autodiff using topological sort

### Neural Network (MLP)

A simple multi-layer perceptron built entirely on top of `Value`:

- **Neuron** — weighted sum of inputs + bias, passed through `tanh`
- **Layer** — a collection of neurons
- **MLP** — stacked layers (architecture used: `[3, 4, 4, 1]`)

### Training Loop

Trained on 4 data points with mean squared error loss and manual gradient descent:

- Forward pass to compute predictions and loss
- `backward()` to compute gradients
- Parameter update: `p.data += -0.01 * p.grad`
- Gradient zeroing between iterations

After 100 iterations the loss drops from ~2.8 to ~0.045 and predictions closely match the targets `[1, -1, -1, 1]`.

### Visualization

Uses Graphviz to render the computation graph, showing each node's data and gradient values.

## Bug Fix: `tanh` backward pass

The original `tanh` backward had a subtle operator precedence bug:

```python
# Bug — Python parses this as: 1 - ((t**2) * out.grad)
self.grad += 1 - (t**2) * out.grad

# Fix — parentheses ensure correct grouping
self.grad += (1 - t**2) * out.grad
```

Because `*` binds tighter than `-`, the gradient was computed as `1 - (t² * grad)` instead of `(1 - t²) * grad`. This caused the network to receive wrong gradients, saturate all outputs to -1, and drive the loss **up** to 8.0 instead of down.

## Requirements

- Python 3
- `numpy`, `matplotlib`, `graphviz`
