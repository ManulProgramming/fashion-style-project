"""Style-recommender API: /health and /predict with Pydantic validation."""
import math
import os
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from .config import MODEL_PATH

MODEL_VERSION = "1.0.0"
N_PIXELS = 784
_cache = {}


class PredictRequest(BaseModel):
    pixels: list[float] = Field(..., min_length=N_PIXELS, max_length=N_PIXELS,
                                description="28x28 greyscale image, row-major, values in [0, 1]")

    @field_validator("pixels")
    @classmethod
    def check_range(cls, v):
        if any((not math.isfinite(p)) or p < 0 or p > 1 for p in v):
            raise ValueError("every pixel must be a finite number in [0, 1]")
        return v


class PredictResponse(BaseModel):
    cluster_id: int
    distance_to_centroid: float
    model_version: str


def _model_path() -> Path:
    return Path(os.environ.get("MODEL_PATH", str(MODEL_PATH)))


def _load_bundle():
    if "bundle" not in _cache:
        path = _model_path()
        if not path.exists():
            raise HTTPException(status_code=503, detail="model artifact not found; run the pipeline first")
        _cache["bundle"] = joblib.load(path)
    return _cache["bundle"]


app = FastAPI(title="Fashion style recommender", version=MODEL_VERSION)


@app.get("/health")
def health():
    return {"status": "ok", "model_artifact_present": _model_path().exists(),
            "model_version": MODEL_VERSION}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    b = _load_bundle()
    z = b["pca"].transform(np.asarray(req.pixels, dtype=np.float32).reshape(1, -1))
    cid = int(b["kmeans"].predict(z)[0])
    dist = float(np.linalg.norm(z - b["kmeans"].cluster_centers_[cid]))
    return PredictResponse(cluster_id=cid, distance_to_centroid=dist,
                           model_version=b.get("version", MODEL_VERSION))
