"""
Single Hidden Layer Network - 3 input (+bias), 2 hidden, 1 output
Trained on sklearn make_circles dataset (binary classification)
Uses ReLU on hidden layer, Sigmoid on output
"""
import numpy as np
from pathlib import Path


class SingleHiddenLayer:
    def __init__(self, input_size=2, hidden_size=2, output_size=1):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.W1 = None
        self.W2 = None

    def sigmoid(self, s):
        return 1 / (1 + np.exp(-np.clip(s, -500, 500)))

    def relu(self, s):
        return np.maximum(0, s)

    def feedforward(self, X):
        """X must have shape (n, 3) - 2 features + bias column of ones"""
        self.z = np.dot(X, self.W1)
        self.activated_z = self.relu(self.z)
        z1 = np.dot(self.activated_z, self.W2)
        return self.sigmoid(z1)

    def predict(self, X):
        pred = self.feedforward(X)
        return (pred >= 0.5).astype(int)

    def load_model(self, path: str = None):
        base = Path(__file__).parent.parent / "Weights"
        weights_path = base / "task2bestmodel.npz"
        if path:
            weights_path = Path(path)
        data = np.load(weights_path, allow_pickle=True)
        self.W1 = data['arr_0']
        self.W2 = data['arr_1']
        return self
