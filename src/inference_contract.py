"""
Inference request/response contract and validation helpers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

CONTRACT_VERSION = "v1"


@dataclass
class InferenceRequest:
    contract_version: str
    model_type: str
    seed: int
    features: dict[str, float]


@dataclass
class InferenceResponse:
    contract_version: str
    model_type: str
    seed: int
    predicted_class: int
    class_name: str
    confidence: float
    probabilities: dict[str, float]


def _to_float(value: Any, feature_name: str) -> float:
    try:
        value_f = float(value)
    except Exception as exc:
        raise ValueError(f"Feature '{feature_name}' must be numeric") from exc
    if not np.isfinite(value_f):
        raise ValueError(f"Feature '{feature_name}' must be finite")
    return value_f


def validate_request_payload(payload: dict[str, Any], feature_names: list[str]) -> InferenceRequest:
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object")

    contract_version = str(payload.get("contract_version", "")).strip()
    if contract_version != CONTRACT_VERSION:
        raise ValueError(
            f"Unsupported contract_version '{contract_version}'. Expected '{CONTRACT_VERSION}'"
        )

    model_type = str(payload.get("model_type", "")).strip().lower()
    if not model_type:
        raise ValueError("model_type is required")

    seed = payload.get("seed", 42)
    try:
        seed = int(seed)
    except Exception as exc:
        raise ValueError("seed must be an integer") from exc

    features = payload.get("features")
    if not isinstance(features, dict):
        raise ValueError("features must be a JSON object")

    missing = [name for name in feature_names if name not in features]
    if missing:
        sample = ", ".join(missing[:5])
        raise ValueError(f"Missing required features ({len(missing)}): {sample}")

    cleaned: dict[str, float] = {}
    for feature_name in feature_names:
        cleaned[feature_name] = _to_float(features[feature_name], feature_name)

    return InferenceRequest(
        contract_version=contract_version,
        model_type=model_type,
        seed=seed,
        features=cleaned,
    )


def build_feature_array(request: InferenceRequest, feature_names: list[str]) -> np.ndarray:
    values = [request.features[name] for name in feature_names]
    return np.asarray(values, dtype=np.float32).reshape(1, -1)
