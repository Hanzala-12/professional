import torch
import pytest

pytest.importorskip("torch_geometric")
from torch_geometric.data import Data

from config import get_model_path, get_split_paths
from evaluate import evaluate_one_model
from train import train_one_model


def _make_data(n_nodes: int, n_features: int, n_classes: int) -> Data:
    x = torch.randn(n_nodes, n_features)
    y = torch.randint(0, n_classes, (n_nodes,))

    idx = torch.arange(n_nodes, dtype=torch.long)
    edge_index = torch.stack([idx, idx], dim=0)
    edge_weight = torch.ones(n_nodes, dtype=torch.float32)

    data = Data(x=x, edge_index=edge_index, edge_weight=edge_weight, y=y)
    data.is_synthetic = torch.zeros(n_nodes, dtype=torch.bool)
    return data


def test_end_to_end_smoke_train_eval_mlp():
    split_mode = "random"
    window_size = 3
    split_paths = get_split_paths(window_size=window_size, split_mode=split_mode)

    train_data = _make_data(96, 12, 6)
    val_data = _make_data(48, 12, 6)
    test_data = _make_data(48, 12, 6)

    torch.save(train_data, split_paths["train"])
    torch.save(val_data, split_paths["val"])
    torch.save(test_data, split_paths["test"])

    seed = 123
    run_metrics = train_one_model(
        model_type="mlp",
        seed=seed,
        split_mode=split_mode,
        window_size=window_size,
        max_epochs=2,
    )

    model_path = get_model_path(model_type="mlp", seed=seed)
    assert model_path.exists()
    assert run_metrics["model"] == "mlp"

    eval_metrics = evaluate_one_model(
        model_type="mlp",
        seed=seed,
        split_mode=split_mode,
        window_size=window_size,
        tsne_samples=64,
    )
    assert "overall_f1" in eval_metrics
