"""
Neural Network Model from Scratch

A fully connected feedforward neural network implemented using NumPy.
Supports configurable hidden layers, activation functions, and training
via backpropagation with gradient descent.
"""

import numpy as np


class NeuralNetwork:
    """A configurable feedforward neural network."""

    def __init__(self, layer_sizes, learning_rate=0.01, seed=None):
        """
        Initialize the neural network.

        Args:
            layer_sizes: List of integers specifying the number of neurons
                         in each layer. E.g. [784, 128, 64, 10] creates a
                         network with 784 inputs, two hidden layers (128, 64),
                         and 10 outputs.
            learning_rate: Step size for gradient descent.
            seed: Random seed for reproducibility.
        """
        if len(layer_sizes) < 2:
            raise ValueError("Network must have at least an input and output layer.")

        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.num_layers = len(layer_sizes)

        if seed is not None:
            np.random.seed(seed)

        # He initialization for weights, zeros for biases
        self.weights = []
        self.biases = []
        for i in range(self.num_layers - 1):
            w = np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * np.sqrt(
                2.0 / layer_sizes[i]
            )
            b = np.zeros((1, layer_sizes[i + 1]))
            self.weights.append(w)
            self.biases.append(b)

    # ------------------------------------------------------------------ #
    #  Activation functions
    # ------------------------------------------------------------------ #

    @staticmethod
    def relu(z):
        return np.maximum(0, z)

    @staticmethod
    def relu_derivative(z):
        return (z > 0).astype(float)

    @staticmethod
    def sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def sigmoid_derivative(a):
        return a * (1 - a)

    @staticmethod
    def softmax(z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    # ------------------------------------------------------------------ #
    #  Forward pass
    # ------------------------------------------------------------------ #

    def forward(self, X):
        """
        Forward propagation through the network.

        Hidden layers use ReLU activation.
        Output layer uses softmax (multi-class) or sigmoid (single output).
        """
        self._layer_inputs = []   # pre-activation (z)
        self._layer_outputs = [X] # post-activation (a)

        a = X
        for i in range(self.num_layers - 1):
            z = a @ self.weights[i] + self.biases[i]
            self._layer_inputs.append(z)

            if i < self.num_layers - 2:
                a = self.relu(z)
            else:
                # Output layer
                if self.layer_sizes[-1] == 1:
                    a = self.sigmoid(z)
                else:
                    a = self.softmax(z)

            self._layer_outputs.append(a)

        return a

    # ------------------------------------------------------------------ #
    #  Loss functions
    # ------------------------------------------------------------------ #

    def compute_loss(self, y_true, y_pred):
        """Cross-entropy loss."""
        m = y_true.shape[0]
        epsilon = 1e-12
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

        if self.layer_sizes[-1] == 1:
            # Binary cross-entropy
            loss = -np.mean(
                y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)
            )
        else:
            # Categorical cross-entropy
            loss = -np.sum(y_true * np.log(y_pred)) / m

        return loss

    # ------------------------------------------------------------------ #
    #  Backward pass
    # ------------------------------------------------------------------ #

    def backward(self, y_true):
        """Backpropagation: compute gradients and update weights."""
        m = y_true.shape[0]
        output = self._layer_outputs[-1]

        # Gradient at the output layer
        dz = output - y_true  # works for both softmax+CE and sigmoid+BCE

        for i in reversed(range(self.num_layers - 1)):
            a_prev = self._layer_outputs[i]

            dw = (a_prev.T @ dz) / m
            db = np.mean(dz, axis=0, keepdims=True)

            if i > 0:
                da_prev = dz @ self.weights[i].T
                dz = da_prev * self.relu_derivative(self._layer_inputs[i - 1])

            # Update parameters
            self.weights[i] -= self.learning_rate * dw
            self.biases[i] -= self.learning_rate * db

    # ------------------------------------------------------------------ #
    #  Training
    # ------------------------------------------------------------------ #

    def fit(self, X, y, epochs=100, batch_size=32, verbose=True):
        """
        Train the neural network.

        Args:
            X: Input features, shape (n_samples, n_features).
            y: Target labels. Shape (n_samples, n_classes) for multi-class
               or (n_samples, 1) for binary classification.
            epochs: Number of full passes through the training data.
            batch_size: Mini-batch size.
            verbose: Print loss every 10 epochs.

        Returns:
            List of loss values recorded each epoch.
        """
        m = X.shape[0]
        history = []

        for epoch in range(1, epochs + 1):
            # Shuffle training data
            indices = np.random.permutation(m)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            # Mini-batch training
            for start in range(0, m, batch_size):
                end = min(start + batch_size, m)
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                self.forward(X_batch)
                self.backward(y_batch)

            # Compute epoch loss on full dataset
            y_pred = self.forward(X)
            loss = self.compute_loss(y, y_pred)
            history.append(loss)

            if verbose and epoch % 10 == 0:
                print(f"Epoch {epoch}/{epochs}  -  loss: {loss:.6f}")

        return history

    # ------------------------------------------------------------------ #
    #  Prediction
    # ------------------------------------------------------------------ #

    def predict(self, X):
        """Return predicted class indices."""
        probabilities = self.forward(X)
        if self.layer_sizes[-1] == 1:
            return (probabilities >= 0.5).astype(int)
        return np.argmax(probabilities, axis=1)

    def predict_proba(self, X):
        """Return class probabilities."""
        return self.forward(X)

    def accuracy(self, X, y):
        """Compute classification accuracy."""
        preds = self.predict(X)
        if self.layer_sizes[-1] == 1:
            labels = y.flatten()
            preds = preds.flatten()
        else:
            labels = np.argmax(y, axis=1)
        return np.mean(preds == labels)


# ====================================================================== #
#  Demo: train on a synthetic dataset
# ====================================================================== #

if __name__ == "__main__":
    np.random.seed(42)

    # --- Generate synthetic spiral dataset (3 classes) ---
    num_classes = 3
    points_per_class = 200
    num_features = 2

    X = np.zeros((points_per_class * num_classes, num_features))
    y = np.zeros((points_per_class * num_classes, num_classes))

    for cls in range(num_classes):
        start = cls * points_per_class
        end = start + points_per_class
        r = np.linspace(0.0, 1, points_per_class)
        theta = (
            np.linspace(cls * 4, (cls + 1) * 4, points_per_class)
            + np.random.randn(points_per_class) * 0.2
        )
        X[start:end, 0] = r * np.sin(theta)
        X[start:end, 1] = r * np.cos(theta)
        y[start:end, cls] = 1  # one-hot

    # --- Shuffle ---
    perm = np.random.permutation(X.shape[0])
    X, y = X[perm], y[perm]

    # --- Split train / test (80/20) ---
    split = int(0.8 * X.shape[0])
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # --- Build and train the network ---
    model = NeuralNetwork(
        layer_sizes=[2, 64, 32, 3],
        learning_rate=0.05,
        seed=42,
    )

    print("Training neural network on synthetic spiral dataset...")
    print(f"Architecture: {model.layer_sizes}")
    print(f"Training samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
    print("-" * 50)

    history = model.fit(X_train, y_train, epochs=100, batch_size=32, verbose=True)

    # --- Evaluate ---
    train_acc = model.accuracy(X_train, y_train)
    test_acc = model.accuracy(X_test, y_test)

    print("-" * 50)
    print(f"Train accuracy: {train_acc:.4f}")
    print(f"Test accuracy:  {test_acc:.4f}")
