"""
Model definitions for graph and tabular baselines.

Models
------
TrafficGNN     : 3-layer GAT with MLP head (proposed model)
EGraphSAGE     : GraphSAGE baseline — Chang & Branco (2021)
BaselineMLP    : 3-layer feedforward (no graph)
CNN1DBaseline  : 1D-CNN over tabular vectors
TabTransformerBaseline : Transformer for tabular data
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import BatchNorm, GATConv, SAGEConv


class TrafficGNN(nn.Module):
    """GAT model for node-level flow classification."""

    def __init__(self, num_features: int, num_classes: int = 5, dropout: float = 0.3):
        super().__init__()
        self.dropout = dropout

        self.gat1 = GATConv(num_features, 128, heads=4, dropout=dropout, concat=True)
        self.bn1 = BatchNorm(512)

        self.gat2 = GATConv(512, 64, heads=4, dropout=dropout, concat=True)
        self.bn2 = BatchNorm(256)

        self.gat3 = GATConv(256, 32, heads=1, dropout=dropout, concat=False)
        self.bn3 = BatchNorm(32)

        self.fc1 = nn.Linear(32, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gat1(x, edge_index, edge_attr=edge_weight)
        x = self.bn1(x)
        x = F.elu(x)

        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gat2(x, edge_index, edge_attr=edge_weight)
        x = self.bn2(x)
        x = F.elu(x)

        x = F.dropout(x, p=self.dropout, training=self.training)
        if return_attention:
            x, (attn_ei, attn_w) = self.gat3(
                x,
                edge_index,
                edge_attr=edge_weight,
                return_attention_weights=True,
            )
        else:
            x = self.gat3(x, edge_index, edge_attr=edge_weight)
        x = self.bn3(x)
        x = F.elu(x)

        x = F.dropout(x, p=0.4, training=self.training)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=0.4, training=self.training)
        out = F.log_softmax(self.fc2(x), dim=1)

        if return_attention:
            return out, (attn_ei, attn_w)
        return out

    def get_embeddings(self, data: Data) -> torch.Tensor:
        """Return penultimate node embeddings for t-SNE and diagnostics."""
        x = data.x
        edge_index = data.edge_index
        edge_weight = getattr(data, "edge_weight", None)

        x = self.gat1(x, edge_index, edge_attr=edge_weight)
        x = self.bn1(x)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=False)

        x = self.gat2(x, edge_index, edge_attr=edge_weight)
        x = self.bn2(x)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=False)

        x = self.gat3(x, edge_index, edge_attr=edge_weight)
        x = self.bn3(x)
        x = F.elu(x)
        return x


class EGraphSAGE(nn.Module):
    """E-GraphSAGE: GraphSAGE for network intrusion detection.

    Reference: Chang & Branco (2021) — "Graph-based solutions with residuals
    for intrusion detection with limited labeled training data."

    This is the standard prior-work GNN baseline this project compares against.
    Architecture follows the original: two SAGEConv layers with ReLU and dropout.
    """

    def __init__(
        self,
        num_features: int,
        num_classes: int = 5,
        hidden: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.conv1 = SAGEConv(num_features, hidden)
        self.bn1   = nn.BatchNorm1d(hidden)
        self.conv2 = SAGEConv(hidden, hidden // 2)
        self.bn2   = nn.BatchNorm1d(hidden // 2)
        self.head  = nn.Linear(hidden // 2, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # SAGEConv does not use edge_weight; arg kept for API compatibility
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return F.log_softmax(self.head(x), dim=1)

    def get_embeddings(self, data: Data) -> torch.Tensor:
        """Return penultimate embeddings (after conv2) for t-SNE."""
        x = self.conv1(data.x, data.edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.conv2(x, data.edge_index)
        x = self.bn2(x)
        return F.relu(x)


class BaselineMLP(nn.Module):
    """Feed-forward baseline for tabular flow features."""

    def __init__(self, num_features: int, num_classes: int = 5, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = edge_index, edge_weight
        return F.log_softmax(self.net(x), dim=1)


class CNN1DBaseline(nn.Module):
    """Simple 1D-CNN baseline over per-flow tabular vectors."""

    def __init__(self, num_features: int, num_classes: int = 5, dropout: float = 0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = edge_index, edge_weight
        x = x.unsqueeze(1)
        x = self.conv(x)
        logits = self.classifier(x)
        return F.log_softmax(logits, dim=1)


class TabTransformerBaseline(nn.Module):
    """TabTransformer-style baseline using feature tokens and self-attention."""

    def __init__(
        self,
        num_features: int,
        num_classes: int = 5,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_features = num_features
        self.feature_embed = nn.Linear(1, d_model)
        self.positional_embed = nn.Parameter(torch.zeros(1, num_features, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = edge_index, edge_weight
        tokens = self.feature_embed(x.unsqueeze(-1))
        tokens = tokens + self.positional_embed
        encoded = self.encoder(tokens)
        pooled = encoded.mean(dim=1)
        logits = self.head(pooled)
        return F.log_softmax(logits, dim=1)


def get_model(
    model_type: str,
    num_features: int,
    num_classes: int = 5,
    dropout: float = 0.3,
) -> nn.Module:
    model_type = model_type.lower().strip()
    if model_type == "gnn":
        return TrafficGNN(num_features=num_features, num_classes=num_classes, dropout=dropout)
    if model_type == "egraphsage":
        return EGraphSAGE(num_features=num_features, num_classes=num_classes, dropout=dropout)
    if model_type == "mlp":
        return BaselineMLP(num_features=num_features, num_classes=num_classes, dropout=dropout)
    if model_type == "cnn1d":
        return CNN1DBaseline(num_features=num_features, num_classes=num_classes, dropout=dropout)
    if model_type == "tabtransformer":
        return TabTransformerBaseline(num_features=num_features, num_classes=num_classes, dropout=dropout)
    raise ValueError(
        f"Unknown model_type '{model_type}'. Supported: gnn, egraphsage, mlp, cnn1d, tabtransformer"
    )


if __name__ == "__main__":
    n_nodes = 64
    n_features = 54
    n_classes = 6

    x = torch.randn(n_nodes, n_features)
    edge_index = torch.randint(0, n_nodes, (2, 320))
    edge_weight = torch.rand(320)

    for mt in ["gnn", "mlp", "cnn1d", "tabtransformer"]:
        model = get_model(mt, num_features=n_features, num_classes=n_classes)
        out = model(x, edge_index=edge_index, edge_weight=edge_weight)
        print(mt, out.shape)
