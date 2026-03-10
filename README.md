# Neural-Network-from-Scratch-using-Numpy

Neural networks implemented from scratch using only NumPy. Purpose of this is to focus on making from scratch not with the performance. It Includes three models: Single Perceptron, Single Hidden Layer, and Multiple Hidden Layer (MNIST). A **web interface** and **REST API** are provided for real-time inference.

![NN Playground](static/ui.png)

## Quick Start

```bash
pip install -r requirements.txt
uvicorn api.main:app --reload
```

Open **http://127.0.0.1:8000** in your browser for the web interface.

---

## Web Interface

The web interface lets you:

- **Choose a model**: Single Perceptron, Single Hidden Layer, or Multiple Hidden Layer
- **Real-time testing**:
  - **Perceptron & Single Layer**: Enter X₁, X₂ coordinates and get predictions
  - **MNIST**: Draw a digit on the canvas and see classification + probability bars

---

## API

Base URL: `http://127.0.0.1:8000`

### List Models

```
GET /api/models
```

Returns available models and descriptions.

### Single Perceptron

```
POST /api/predict/perceptron
Content-Type: application/json

{
  "x1": 0.5,
  "x2": 0.5
}

Response:
{
  "prediction": 1,
  "probability": 0.92,
  "class": "Class 1"
}
```

### Single Hidden Layer

```
POST /api/predict/single_layer
Content-Type: application/json

{
  "x1": 0.5,
  "x2": 0.5
}

Response:
{
  "prediction": 1,
  "probability": 0.85,
  "class": "Class 1"
}
```

### Multiple Hidden Layer (MNIST)

```
POST /api/predict/multiple_layer
Content-Type: application/json

{
  "pixels": [0, 0, ..., 255, ...]  // 784 values, 0-255, row-major 28x28
}

Response:
{
  "prediction": 3,
  "digit": 3,
  "probabilities": {"0": 0.01, "1": 0.02, ..., "3": 0.85, ...}
}
```

---

## Dependencies

- Numpy
- FastAPI
- Uvicorn
- python-multipart

For the Jupyter notebooks you also need:
- Matplotlib (graphs)
- scikit-learn (TSNE, shuffle)
- OpenCV (MNIST loading, optional)

---

## Single Perceptron

Binary classifier with one neuron. Trained on randomly generated 2D points (classes 0 and 1).

- **Input**: 2 features + bias
- **Output**: Sigmoid probability, threshold 0.5
- **Weights**: `Weights/bestmodelTask1.npy`
- **Training**: Epochs = 5000, LR = 0.0001

---

## Single Hidden Layer

Binary classifier with 3 input, 2 hidden, 1 output. Trained on `sklearn.datasets.make_circles`.

- **Input**: 2 features + bias (4 total)
- **Hidden**: 2 neurons, ReLU
- **Output**: Sigmoid
- **Weights**: `Weights/task2bestmodel.npz`
- **Training**: Epochs = 5000, LR = 0.0001

---

## Multiple Hidden Layer (MNIST)

Digit classifier for 28×28 grayscale images.

- **Architecture**: 784 → 128 → 128 → 10
- **Hidden**: Sigmoid
- **Output**: Softmax
- **Preprocessing**: Mean subtraction + /255
- **Weights**: `Weights/BestModelTask3.npz`
- **Training**: Epochs = 100, LR = 0.1, ~75% test accuracy

---

## Project Structure

```
├── api/
│   └── main.py           # FastAPI app & endpoints
├── models/
│   ├── single_perceptron.py
│   ├── single_hidden_layer.py
│   └── multiple_hidden_layer.py
├── Weights/
│   ├── bestmodelTask1.npy
│   ├── task2bestmodel.npz
│   └── BestModelTask3.npz
├── Jupyter files/
│   ├── Single Perceptron.ipynb
│   ├── Single hidden layer.ipynb
│   └── Multiple hidden layer.ipynb.ipynb
├── static/
│   └── index.html        # Web UI
├── requirements.txt
└── README.md
```

---

## Model Files

Pre-trained weights are in the `Weights/` folder. Ensure they are present before running the API or web interface.
