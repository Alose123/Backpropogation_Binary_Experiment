# Backpropagation: Binary Symmetry Experiment

I implemented a simple neural network from scratch to reproduce the binary symmetry experiment presented in the 1986 paper *Learning representations by back-propagating errors*. The goal of this project was to understand the mathematics behind backpropagation by implementing the forward pass, gradient calculations and weight updates manually.

The implementation uses **NumPy only** for numerical computation — no PyTorch, TensorFlow or automatic differentiation.

## Experiment

The task is to classify six-element binary vectors according to whether they are symmetrical about their midpoint. There are 64 possible inputs, eight of which are symmetrical.

- Symmetrical: `[1, 0, 1, 1, 0, 1]` → 1
- Non-symmetrical: `[1, 0, 1, 0, 0, 1]` → 0

## Network and training

- Architecture: 6 input units → 2 hidden units → 1 output unit
- Optimization: full-batch gradient descent with momentum
- Learning rate: 0.1
- Momentum coefficient: 0.9
- Training iterations: 7,000
- Random seed: 42

### Activation function

The sigmoid function is used in both the hidden and output layers:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

Its derivative is used during backpropagation:

$$
\sigma'(z) = \sigma(z)\bigl(1 - \sigma(z)\bigr)
$$

### Error function

The loss is half the sum of squared errors across all 64 inputs:

$$
E = \frac{1}{2}\sum_{c=1}^{64}(\hat{y}_c - y_c)^2
$$

Here, $\hat{y}_c$ is the network output and $y_c$ is the target label for input $c$.

### Weight adjustment

The weights are updated using gradient descent with momentum:

$$
\Delta w_t = \alpha \Delta w_{t-1} - \eta \frac{\partial E}{\partial w_t}
$$

$$
w_{t+1} = w_t + \Delta w_t
$$

where $\eta = 0.1$ is the learning rate, $\alpha = 0.9$ is the momentum coefficient, and $\Delta w_{-1} = 0$ is the initial momentum term. Biases are updated using the same rule.

## Results

| Metric | Result |
| --- | ---: |
| Correct classifications | 64 / 64 |
| Classification accuracy | 100% |
| Symmetrical cases correctly identified | 8 / 8 |
| Loss | 0.01691 |
| Average output for symmetrical inputs | 0.95266 |
| Average output for non-symmetrical inputs | 0.00890 |

All 64 possible inputs are used for both training and evaluation. These results show that the network learned the symmetry classification task over its complete finite input space; they are not a measure of performance on a separate test set.

## How to run

```bash
pip install numpy
python binary_experiment.py
```

## Reference

Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). [Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0). *Nature*, 323, 533–536.

The experiment is based on Figure 1 of the paper, with a different weight initialization and training duration.
