"""
Single Perceptron Model - Binary classification with 2 input features + bias
Trained on randomly generated separable data (class 0 and 1)
"""
import numpy as np
from pathlib import Path


class SinglePerceptron:
    def __init__(self, input_size=2, output_size=1):
        self.input_size = input_size
        self.output_size = output_size
        self.W1 = None

    def sigmoid(self, s):
        return 1 / (1 + np.exp(-np.clip(s, -500, 500)))

    def feedforward(self, X):
        """X must have shape (n, 3) - 2 features + bias column of ones"""
        z = np.dot(X, self.W1)
        return self.sigmoid(z)

    def predict(self, X):
        pred = self.feedforward(X)
        return (pred >= 0.5).astype(int)

    def load_model(self, path: str):
        weights_path = Path(path)
        if not weights_path.is_absolute():
            base = Path(__file__).parent.parent / "Weights"
            weights_path = base / "bestmodelTask1.npy"
        self.W1 = np.load(weights_path, allow_pickle=True)
        return self
