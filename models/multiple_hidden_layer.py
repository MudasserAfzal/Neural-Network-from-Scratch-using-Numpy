"""
Multiple Hidden Layer Network - MNIST digit classifier
Architecture: 784 -> 128 (sigmoid) -> 128 (sigmoid) -> 10 (softmax)
Trained on MNIST with mean subtraction and /255 normalization
"""
import numpy as np
from pathlib import Path


class MultipleHiddenLayer:
    def __init__(self, input_size=784, hidden1=128, hidden2=128, output_size=10):
        self.input_size = input_size
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.output_size = output_size
        self.model = {
            'w1': None, 'b1': None,
            'w2': None, 'b2': None,
            'w3': None, 'b3': None
        }

    def sigmoid(self, s):
        return 1 / (1 + np.exp(-np.clip(s, -500, 500)))

    def softmax(self, s):
        e = np.exp(s - np.max(s))
        return e / np.sum(e, axis=1, keepdims=True)

    def feedforward(self, X):
        """X: (n, 784) - flattened 28x28, preprocessed (mean sub + /255)"""
        w1, b1 = self.model['w1'], self.model['b1']
        w2, b2 = self.model['w2'], self.model['b2']
        w3, b3 = self.model['w3'], self.model['b3']

        z1 = X.dot(w1) + b1
        a1 = self.sigmoid(z1)
        z2 = a1.dot(w2) + b2
        a2 = self.sigmoid(z2)
        z3 = a2.dot(w3) + b3
        a3 = self.softmax(z3)
        return a3

    def predict(self, X):
        probs = self.feedforward(X)
        return np.argmax(probs, axis=1)

    def predict_proba(self, X):
        return self.feedforward(X)

    def preprocess(self, img):
        """Preprocess 28x28 or (784,) image: mean subtraction + /255"""
        arr = np.array(img, dtype=np.float64).flatten()
        if arr.size != 784:
            raise ValueError(f"Expected 784 pixels, got {arr.size}")
        return (arr - int(np.mean(arr))) / 255.0

    def load_model(self, path: str = None):
        base = Path(__file__).parent.parent / "Weights"
        weights_path = base / "BestModelTask3.npz"
        if path:
            weights_path = Path(path)
        data = np.load(weights_path, allow_pickle=True)
        self.model['w1'] = data['arr_0']
        self.model['b1'] = data['arr_1']
        self.model['w2'] = data['arr_2']
        self.model['b2'] = data['arr_3']
        self.model['w3'] = data['arr_4']
        self.model['b3'] = data['arr_5']
        return self
