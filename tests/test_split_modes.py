import pandas as pd
import pytest

pytest.importorskip("torch_geometric")

from graph_builder import build_conversation_edges, build_conversation_graph


def _conversation_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "srcip": ["10.0.0.1", "10.0.0.1", "10.0.0.1", "10.0.0.2", "10.0.0.2", "10.0.0.9"],
            "dstip": ["10.0.1.1", "10.0.1.1", "10.0.1.1", "10.0.1.2", "10.0.1.2", "10.0.1.9"],
            "dsport": [443, 443, 443, 53, 53, 22],
            "proto": ["tcp", "tcp", "tcp", "udp", "udp", "tcp"],
        }
    )


def _conv_key(df: pd.DataFrame, idx: int) -> tuple[str, str, str, str]:
    return (
        str(df.at[idx, "srcip"]),
        str(df.at[idx, "dstip"]),
        str(df.at[idx, "dsport"]),
        str(df.at[idx, "proto"]),
    )


def test_conversation_edges_connect_only_same_key():
    df = _conversation_df().reset_index(drop=True)
    src_edges, dst_edges = build_conversation_edges(df)

    assert len(src_edges) == len(dst_edges)
    assert len(src_edges) == 6  # 3-flow convo => 4 edges, 2-flow convo => 2 edges

    for src, dst in zip(src_edges, dst_edges):
        assert _conv_key(df, src) == _conv_key(df, dst)


def test_raw_conversation_edges_have_no_self_loops():
    df = _conversation_df().reset_index(drop=True)
    src_edges, dst_edges = build_conversation_edges(df)
    assert all(src != dst for src, dst in zip(src_edges, dst_edges))


def test_build_conversation_graph_returns_edge_index_tensor():
    df = _conversation_df().reset_index(drop=True)
    edge_index = build_conversation_graph(df)
    assert edge_index.shape[0] == 2
    assert edge_index.shape[1] == 6


def test_isolated_flows_produce_empty_edge_index():
    df = pd.DataFrame(
        {
            "srcip": ["1.1.1.1", "2.2.2.2"],
            "dstip": ["3.3.3.3", "4.4.4.4"],
            "dsport": [80, 443],
            "proto": ["tcp", "udp"],
        }
    )
    edge_index = build_conversation_graph(df)
    assert edge_index.shape == (2, 0)
