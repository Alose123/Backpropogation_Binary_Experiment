import numpy as np
from itertools import product


# Generate all 64 possible combinations of six binary inputs
X = np.array(list(product([0, 1], repeat=6)), dtype=float)

print(X.shape)
print(X[:5])

# Assign a label of 1 to symmetrical inputs and 0 to all other inputs
y = []

for row in X:
    if row[0] == row[5] and row[1] == row[4] and row[2] == row[3]:
        y.append(1)
    else:
        y.append(0)

y = np.array(y, dtype=float)


# Network architecture: six input units, two hidden units, and one output unit
input_units = 6
hidden_units = 2
output_units = 1

# Hyperparameters: learning rate and momentum coefficient
learning_rate = 0.1
alpha = 0.9

# Random number generator with a fixed seed for reproducibility
rng = np.random.default_rng(42)

# Initialize weights using normal distributions scaled by layer size
W1 = rng.normal(
    0, np.sqrt(2 / input_units),
    size=(input_units, hidden_units)
)

W2 = rng.normal(
    0, np.sqrt(1 / hidden_units),
    size=(hidden_units, output_units)
)

# Initialize biases for the hidden and output layers
b1 = np.full((1, hidden_units), 0.1)
b2 = np.zeros((1, output_units))

# Initialize momentum terms for weights and biases
vW1 = np.zeros_like(W1)
vW2 = np.zeros_like(W2)
vb1 = np.zeros_like(b1)
vb2 = np.zeros_like(b2)


# Sigmoid activation function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# Reshape labels to match the dimensions of the network output
Y = y.reshape(-1, 1)


# Train the network for 7,000 iterations using all 64 inputs in each iteration
for i in range(7000):
    # Forward propagation through the hidden and output layers
    Z1 = X @ W1 + b1
    H1 = sigmoid(Z1)
    Z2 = H1 @ W2 + b2
    H2 = sigmoid(Z2)

    # Compute the sum of squared errors, scaled by 1/2
    E_new = 1 / 2 * np.sum((H2 - Y)**2)

    # Backpropagation: compute output-layer weight gradients using the chain rule
    dE_dH2 = H2 - Y
    dH2_DZ2 = H2 * (1 - H2)
    dE_dZ2 = dE_dH2 * dH2_DZ2
    dE_dW2 = H1.T @ dE_dZ2

    # Propagate the error to the hidden layer and compute its weight gradients
    dE_dH1 = dE_dZ2 @ W2.T
    dH1_dZ1 = H1 * (1 - H1)
    dE_dZ1 = dE_dH1 * dH1_dZ1
    dE_dW1 = X.T @ dE_dZ1

    # Compute bias gradients by summing over all inputs
    dE_db2 = np.sum(dE_dZ2, axis=0, keepdims=True)
    dE_db1 = np.sum(dE_dZ1, axis=0, keepdims=True)

    # Update weights and biases using gradient descent with momentum
    vW1 = alpha * vW1 - learning_rate * dE_dW1
    W1 += vW1
    vW2 = alpha * vW2 - learning_rate * dE_dW2
    W2 += vW2
    vb1 = alpha * vb1 - learning_rate * dE_db1
    b1 += vb1
    vb2 = alpha * vb2 - learning_rate * dE_db2
    b2 += vb2


# Report the error from the last forward pass
print(E_new)

# Convert the last forward-pass outputs into binary predictions
predictions = (H2 >= 0.5).astype(int)

# Evaluate classification accuracy over all 64 inputs
print("Predicted symmetrical:", np.sum(predictions))
print("Actual symmetrical:", np.sum(Y))
print("Correct predictions:", np.sum(predictions == Y))
print("Accuracy:", np.mean(predictions == Y))

# Compare the average network output for the two classes
print("Average output for symmetrical cases:", np.mean(H2[Y[:, 0] == 1]))
print("Average output for nonsymmetrical cases:", np.mean(H2[Y[:, 0] == 0]))
