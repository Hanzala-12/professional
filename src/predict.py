"""
predict.py
Stable inference CLI with strict input validation and versioned artifact checks.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from config import (
    FEATURE_NAMES_PATH,
    SCALER_PATH,
    SKLEARN_MODEL_TYPES,
    TORCH_MODEL_TYPES,
    get_model_manifest_path,
    get_model_path,
    get_split_paths,
)
from inference_contract import (
    CONTRACT_VERSION,
    InferenceResponse,
    build_feature_array,
    validate_request_payload,
)
from model import get_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["BENIGN", "DoS/DDoS", "PortScan", "Bot", "WebAttack", "Infiltration"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _load_manifest(model_type: str, seed: int) -> dict[str, Any]:
    manifest_path = get_model_manifest_path(model_type=model_type, seed=seed)
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Model manifest not found at {manifest_path}. Re-train model to generate versioned artifacts."
        )
    with open(manifest_path, encoding="utf-8") as file_obj:
        return json.load(file_obj)


def _load_model(model_type: str, seed: int, num_features: int):
    model_path = get_model_path(model_type=model_type, seed=seed)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run train.py for this model/seed first."
        )

    if model_type in TORCH_MODEL_TYPES:
        model = get_model(model_type=model_type, num_features=num_features, num_classes=len(CLASS_NAMES))
        model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
        model.to(DEVICE)
        model.eval()
        return model

    if model_type in SKLEARN_MODEL_TYPES:
        return joblib.load(model_path)

    raise ValueError(f"Unsupported model_type '{model_type}'")


def _predict_scaled(model_type: str, model, x_scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if model_type in TORCH_MODEL_TYPES:
        x = torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)
        edge_index = torch.tensor([[0], [0]], dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            logits = model(x, edge_index, edge_weight=None)
            probs = torch.exp(logits).cpu().numpy()
        preds = np.argmax(probs, axis=1)
        return preds, probs

    probs = model.predict_proba(x_scaled) if hasattr(model, "predict_proba") else None
    preds = model.predict(x_scaled)
    if probs is None:
        probs = np.eye(len(CLASS_NAMES), dtype=np.float32)[preds]
    return preds, probs


def predict_from_payload(payload: dict[str, Any]) -> InferenceResponse:
    feature_names = joblib.load(FEATURE_NAMES_PATH)
    scaler = joblib.load(SCALER_PATH)

    request = validate_request_payload(payload, feature_names=feature_names)
    manifest = _load_manifest(model_type=request.model_type, seed=request.seed)

    if manifest.get("artifact_version") != CONTRACT_VERSION:
        raise ValueError(
            "Artifact version mismatch. "
            f"Manifest has {manifest.get('artifact_version')} but contract requires {CONTRACT_VERSION}."
        )
    if int(manifest.get("num_features", -1)) != len(feature_names):
        raise ValueError("Manifest feature count does not match preprocessing feature schema")

    model = _load_model(model_type=request.model_type, seed=request.seed, num_features=len(feature_names))

    features = build_feature_array(request, feature_names=feature_names)
    features_scaled = scaler.transform(features).astype(np.float32)

    start = time.perf_counter()
    pred, probs = _predict_scaled(request.model_type, model, features_scaled)
    latency_ms = (time.perf_counter() - start) * 1000.0

    pred_idx = int(pred[0])
    prob_vec = probs[0].astype(float)
    response = InferenceResponse(
        contract_version=CONTRACT_VERSION,
        model_type=request.model_type,
        seed=request.seed,
        predicted_class=pred_idx,
        class_name=CLASS_NAMES[pred_idx],
        confidence=float(prob_vec[pred_idx]),
        probabilities={name: float(prob_vec[i]) for i, name in enumerate(CLASS_NAMES)},
    )

    logger.info("Inference complete in %.3f ms | predicted=%s", latency_ms, response.class_name)
    return response


def _demo_payload(model_type: str, seed: int, split_mode: str, window_size: int) -> dict[str, Any]:
    feature_names = joblib.load(FEATURE_NAMES_PATH)
    split_paths = get_split_paths(window_size=window_size, split_mode=split_mode)
    test_data = torch.load(split_paths["test"], weights_only=False)
    idx = int(torch.randint(0, test_data.x.shape[0], (1,)).item())

    # Demo uses already-scaled test features, so we reverse-scale approximately for contract testing.
    scaler = joblib.load(SCALER_PATH)
    scaled = test_data.x[idx].cpu().numpy().reshape(1, -1)
    raw_approx = scaler.inverse_transform(scaled)[0]

    payload = {
        "contract_version": CONTRACT_VERSION,
        "model_type": model_type,
        "seed": seed,
        "features": {feature_names[i]: float(raw_approx[i]) for i in range(len(feature_names))},
    }
    logger.info("Demo sample index=%d true_label=%s", idx, CLASS_NAMES[int(test_data.y[idx].item())])
    return payload


def _print_response(response: InferenceResponse) -> None:
    print(json.dumps(response.__dict__, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stable inference CLI for trained traffic models")
    parser.add_argument("--payload_json", type=str, default=None, help="JSON payload string")
    parser.add_argument("--payload_file", type=str, default=None, help="Path to JSON payload file")
    parser.add_argument("--model_type", type=str, default="gnn", help="Model type for --demo mode")
    parser.add_argument("--seed", type=int, default=42, help="Model seed for artifact lookup")
    parser.add_argument("--demo", action="store_true", help="Run demo request using a random test sample")
    parser.add_argument(
        "--split_mode",
        type=str,
        default="random",
        choices=["random", "time", "host"],
        help="Split mode for demo sample loading",
    )
    parser.add_argument("--window_size", type=int, default=30, help="Window size for demo split files")
    args = parser.parse_args()

    if args.demo:
        payload = _demo_payload(
            model_type=args.model_type,
            seed=args.seed,
            split_mode=args.split_mode,
            window_size=args.window_size,
        )
    elif args.payload_file:
        with open(args.payload_file, encoding="utf-8") as file_obj:
            payload = json.load(file_obj)
    elif args.payload_json:
        payload = json.loads(args.payload_json)
    else:
        raise SystemExit("Provide one of: --demo, --payload_json, --payload_file")

    response = predict_from_payload(payload)
    _print_response(response)


if __name__ == "__main__":
    main()
