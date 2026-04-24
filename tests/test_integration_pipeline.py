import pytest

pytest.importorskip("torch_geometric")

import torch
from torch_geometric.data import Data

from config import UNIFIED_GRAPH_UNSW_PATH, get_model_path
from evaluate import evaluate_one_model
from model import get_model
from train import train_one_model


def _make_unified_graph(n_nodes: int, n_features: int) -> Data:
    x = torch.randn(n_nodes, n_features)
    y = torch.randint(0, 3, (n_nodes,))

    idx = torch.arange(n_nodes, dtype=torch.long)
    edge_index = torch.stack([idx, idx], dim=0)

    data = Data(x=x, edge_index=edge_index, y=y)
    data.train_mask = torch.zeros(n_nodes, dtype=torch.bool)
    data.val_mask = torch.zeros(n_nodes, dtype=torch.bool)
    data.test_mask = torch.zeros(n_nodes, dtype=torch.bool)

    data.train_mask[: int(n_nodes * 0.6)] = True
    data.val_mask[int(n_nodes * 0.6) : int(n_nodes * 0.8)] = True
    data.test_mask[int(n_nodes * 0.8) :] = True
    return data


def test_end_to_end_smoke_train_eval_mlp_inductive():
    graph = _make_unified_graph(n_nodes=60, n_features=10)
    UNIFIED_GRAPH_UNSW_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(graph, UNIFIED_GRAPH_UNSW_PATH)

    seed = 123
    run_metrics = train_one_model(
        model_type="mlp",
        seed=seed,
        dataset="unsw_nb15",
        eval_mode="inductive",
        split_mode="time",
        max_epochs=2,
    )

    model_path = get_model_path(model_type="mlp", seed=seed)
    assert model_path.exists()
    assert run_metrics["model"] == "mlp"
    assert "overall_f1" in run_metrics

    eval_metrics = evaluate_one_model(
        model_type="mlp",
        seed=seed,
        dataset="unsw_nb15",
        eval_mode="inductive",
        split_mode="time",
        window_size=30,
        tsne_samples=64,
    )
    assert "overall_f1" in eval_metrics


def test_single_flow_inference_isolation_valid_prediction():
    model = get_model(model_type="gnn", num_features=6, num_classes=4)
    model.eval()

    x = torch.randn(1, 6)
    edge_index = torch.tensor([[0], [0]], dtype=torch.long)

    with torch.no_grad():
        logits = model(x, edge_index)

    assert logits.shape == (1, 4)
    pred = int(torch.argmax(logits, dim=1).item())
    assert 0 <= pred < 4
