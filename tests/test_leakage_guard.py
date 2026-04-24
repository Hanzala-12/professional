import pytest

pytest.importorskip("torch_geometric")

import torch
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader

from train import build_inductive_context_graph


def _make_graph() -> Data:
    x = torch.randn(5, 4)
    y = torch.tensor([0, 1, 0, 1, 1], dtype=torch.long)

    edges = [
        (0, 1),
        (1, 0),
        (0, 2),
        (2, 0),
        (0, 3),
        (3, 0),
        (1, 4),
        (4, 1),
        (3, 4),
        (4, 3),
        (0, 0),
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 4),
    ]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

    g = Data(x=x, y=y, edge_index=edge_index)
    g.train_mask = torch.tensor([True, True, False, False, False])
    g.val_mask = torch.tensor([False, False, True, False, False])
    g.test_mask = torch.tensor([False, False, False, True, True])
    return g


def test_context_graph_removes_test_to_test_edges_and_non_target_splits():
    graph = _make_graph()
    context = build_inductive_context_graph(graph, target_mask=graph.test_mask)

    train = graph.train_mask
    val = graph.val_mask
    test = graph.test_mask

    for src, dst in context.edge_index.t().tolist():
        valid_train_train = bool(train[src] and train[dst])
        valid_train_test = bool((train[src] and test[dst]) or (test[src] and train[dst]))
        valid_test_self = bool(test[src] and test[dst] and src == dst)

        assert not bool(val[src] or val[dst])
        assert valid_train_train or valid_train_test or valid_test_self


def test_neighbor_loader_for_single_test_seed_never_samples_other_test_nodes():
    graph = _make_graph()
    context = build_inductive_context_graph(graph, target_mask=graph.test_mask)

    seed_node = 3
    input_nodes = torch.tensor([seed_node], dtype=torch.long)

    try:
        loader = NeighborLoader(
            context,
            num_neighbors=[10, 5],
            input_nodes=input_nodes,
            batch_size=1,
            shuffle=False,
        )

        for batch in loader:
            sampled_global_ids = batch.n_id.cpu().tolist()
            assert 4 not in sampled_global_ids
            assert all(node_id in {0, 1, 3} for node_id in sampled_global_ids)
    except (ImportError, RuntimeError, OSError) as exc:
        pytest.skip(f"NeighborLoader backend unavailable in this environment: {exc}")
