"""
Neural Network API - FastAPI backend for inference on all three models
"""
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
import sys
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.single_perceptron import SinglePerceptron
from models.single_hidden_layer import SingleHiddenLayer
from models.multiple_hidden_layer import MultipleHiddenLayer

app = FastAPI(
    title="Neural Network from Scratch API",
    description="API for Single Perceptron, Single Hidden Layer, and Multiple Hidden Layer models",
    version="1.0.0"
)

# Lazy-loaded models
_models = {}


def get_model(name: str):
    if name not in _models:
        if name == "perceptron":
            m = SinglePerceptron()
            m.load_model("Weights/bestmodelTask1.npy")
            _models[name] = m
        elif name == "single_layer":
            m = SingleHiddenLayer()
            m.load_model()
            _models[name] = m
        elif name == "multiple_layer":
            m = MultipleHiddenLayer()
            m.load_model()
            _models[name] = m
        else:
            raise HTTPException(status_code=400, detail=f"Unknown model: {name}")
    return _models[name]


# Request/Response schemas
class PerceptronRequest(BaseModel):
    x1: float
    x2: float


class SingleLayerRequest(BaseModel):
    x1: float
    x2: float


class MNISTRequest(BaseModel):
    pixels: List[float]  # 784 values, row-major 28x28


@app.get("/")
async def root():
    return FileResponse(Path(__file__).parent.parent / "static" / "index.html")


@app.get("/api/models")
async def list_models():
    return {
        "models": [
            {"id": "perceptron", "name": "Single Perceptron", "description": "Binary classifier, 2 inputs"},
            {"id": "single_layer", "name": "Single Hidden Layer", "description": "2 hidden neurons, circle data"},
            {"id": "multiple_layer", "name": "Multiple Hidden Layer", "description": "MNIST digit classifier 784→128→128→10"}
        ]
    }


@app.post("/api/predict/perceptron")
async def predict_perceptron(req: PerceptronRequest):
    model = get_model("perceptron")
    X = np.array([[req.x1, req.x2, 1.0]])  # append bias
    pred = model.predict(X)[0, 0]
    prob = float(model.feedforward(X)[0, 0])
    return {"prediction": int(pred), "probability": prob, "class": "Class 1" if pred else "Class 0"}


@app.post("/api/predict/single_layer")
async def predict_single_layer(req: SingleLayerRequest):
    model = get_model("single_layer")
    X = np.array([[req.x1, req.x2, 1.0]])
    pred = model.predict(X)[0, 0]
    prob = float(model.feedforward(X)[0, 0])
    return {"prediction": int(pred), "probability": prob, "class": "Class 1" if pred else "Class 0"}


@app.post("/api/predict/multiple_layer")
async def predict_multiple_layer(req: MNISTRequest):
    if len(req.pixels) != 784:
        raise HTTPException(status_code=400, detail="Expected 784 pixel values (28x28)")
    model = get_model("multiple_layer")
    arr = np.array(req.pixels, dtype=np.float64)  # 0-255 from canvas
    preprocessed = model.preprocess(arr)
    X = preprocessed.reshape(1, 784)
    pred = model.predict(X)[0]
    probs = model.predict_proba(X)[0].tolist()
    return {
        "prediction": int(pred),
        "digit": int(pred),
        "probabilities": {str(i): round(p, 4) for i, p in enumerate(probs)}
    }


# Serve static files
static_path = Path(__file__).parent.parent / "static"
if static_path.exists():
    app.mount("/static", StaticFiles(directory=str(static_path)), name="static")
