"""
api.py
Deployment-style inference API exposing a stable /v1/predict contract.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from inference_contract import CONTRACT_VERSION
from predict import predict_from_payload


class PredictRequest(BaseModel):
    contract_version: str = Field(..., description="Must be v1")
    model_type: str = Field(..., description="Model type (gnn/mlp/rf/xgboost/lightgbm/cnn1d/tabtransformer)")
    seed: int = Field(default=42)
    features: dict[str, Any]


app = FastAPI(title="Encrypted Traffic Malware Inference API", version=CONTRACT_VERSION)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "contract_version": CONTRACT_VERSION}


@app.post("/v1/predict")
def predict_endpoint(request: PredictRequest) -> dict[str, Any]:
    try:
        response = predict_from_payload(request.model_dump())
        return response.__dict__
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
