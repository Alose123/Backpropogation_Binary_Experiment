# Backpropagation: Binary Symmetry Experiment

I implemented a simple neural network from scratch to reproduce the binary symmetry experiment presented in the 1986 paper *Learning representations by back-propagating errors*. The goal of this project was to understand the mathematics behind backpropagation by implementing the forward pass, gradient calculations and weight updates manually.

The implementation uses **NumPy only** for numerical computation — no PyTorch, TensorFlow or automatic differentiation.

## Experiment

The task is to classify six-element binary vectors according to whether they are symmetrical about their midpoint. There are 64 possible inputs, eight of which are symmetrical.

- Symmetrical: `[1, 0, 1, 1, 0, 1]` → 1
- Non-symmetrical: `[1, 0, 1, 0, 0, 1]` → 0

## Network and training

- Architecture: 6 input units → 2 hidden units → 1 output unit
- Activation function: sigmoid in both layers
- Loss function: half the sum of squared errors
- Optimization: full-batch gradient descent with momentum
- Learning rate: 0.1
- Momentum coefficient: 0.9
- Training iterations: 7,000
- Random seed: 42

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
