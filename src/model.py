"""
# UPGRADED v3 — reproducibility + ablation + significance
model.py  –  Step 3: GNN & Baseline MLP Model Definitions
──────────────────────────────────────────────────────────
TrafficGNN  – 3-layer Graph Attention Network (GAT) for node-level
              traffic classification (no payload inspection).
BaselineMLP – standard feed-forward network for comparison.

Design rationale
----------------
We use GAT (Veličković et al., 2018) rather than GCN because
attention weights provide per-edge explainability: we can visualise
WHICH neighbouring flows most influenced each classification decision.

Node-level classification note
--------------------------------
Each network flow is one node; we predict a label per node.
Global pooling is NOT applied here (that would give one label per graph).
The MLP baseline ignores graph structure entirely.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, BatchNorm, global_mean_pool

# UPGRADED v3 — reproducibility + ablation + significance
# ── Reproducibility ──────────────────────
import os, random
SEED = 42
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)

import numpy as np
np.random.seed(SEED)

import torch
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# ─────────────────────────────────────────

# ── Reproducibility (v3 – full determinism) ──────────────────────────────────
import os, random
SEED = 42
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
import numpy as np; np.random.seed(SEED)
import torch
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# ─────────────────────────────────────────────────────────────────────────────


# ── TrafficGNN ─────────────────────────────────────────────────────────────────

class TrafficGNN(nn.Module):
    """Graph Attention Network for per-flow traffic classification.

    Architecture
    ------------
    GAT-1 : (num_features → 128, heads=4, concat) → 512-d
    BN + ELU + Dropout
    GAT-2 : (512 → 64, heads=4, concat) → 256-d
    BN + ELU + Dropout
    GAT-3 : (256 → 32, heads=1, concat=False) → 32-d
    BN + ELU + Dropout
    Linear(32 → 64) → ReLU → Dropout(0.4)
    Linear(64 → num_classes)
    LogSoftmax

    Parameters
    ----------
    num_features : int  Number of input node features.
    num_classes  : int  Number of output classes (default 6).
    dropout      : float  Dropout probability for GAT layers (default 0.3).
    """

    def __init__(self, num_features: int, num_classes: int = 6, dropout: float = 0.3):
        super().__init__()
        self.dropout = dropout

        # ── GAT layers ────────────────────────────────────────────────────────
        self.gat1 = GATConv(num_features, 128, heads=4, dropout=dropout, concat=True)
        self.bn1  = BatchNorm(512)   # 128 × 4

        self.gat2 = GATConv(512, 64, heads=4, dropout=dropout, concat=True)
        self.bn2  = BatchNorm(256)   # 64 × 4

        self.gat3 = GATConv(256, 32, heads=1, dropout=dropout, concat=False)
        self.bn3  = BatchNorm(32)

        # ── Classifier head ───────────────────────────────────────────────────
        self.fc1 = nn.Linear(32, 64)
        self.fc2 = nn.Linear(64, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialise linear layers with Kaiming uniform."""
        for m in [self.fc1, self.fc2]:
            nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple:
        """Forward pass (node-level classification).

        Parameters
        ----------
        x              : FloatTensor  [N, F]  Node feature matrix.
        edge_index     : LongTensor   [2, E]  Graph connectivity in COO format.
        edge_weight    : FloatTensor  [E]     Optional conversation-time edge weights.
                                              Passed as edge_attr to each GATConv layer.
        return_attention : bool  If True, also return attention weights from
                                 the last GAT layer (for explainability).

        Returns
        -------
        out : LogSoftmax tensor [N, num_classes]  (always)
        attn : (edge_index, alpha) tuple           (only if return_attention=True)
        """
        # ── UPGRADED v2: pass edge_weight as edge_attr to all GAT layers ────
        # edge_attr injects temporal proximity into the attention mechanism:
        # edges between flows closer in time receive higher initial weight.
        ew = edge_weight  # alias for brevity; may be None

        # GAT block 1
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gat1(x, edge_index, edge_attr=ew)
        x = self.bn1(x)
        x = F.elu(x)

        # GAT block 2
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gat2(x, edge_index, edge_attr=ew)
        x = self.bn2(x)
        x = F.elu(x)

        # GAT block 3 – optionally return attention weights
        x = F.dropout(x, p=self.dropout, training=self.training)
        if return_attention:
            x, (attn_ei, attn_w) = self.gat3(
                x, edge_index, edge_attr=ew, return_attention_weights=True
            )
        else:
            x = self.gat3(x, edge_index, edge_attr=ew)
        x = self.bn3(x)
        x = F.elu(x)

        # Classifier head
        x = F.dropout(x, p=0.4, training=self.training)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=0.4, training=self.training)
        out = F.log_softmax(self.fc2(x), dim=1)

        if return_attention:
            return out, (attn_ei, attn_w)
        return out

    def get_embeddings(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor = None,
    ) -> torch.Tensor:
        """Return 32-d node embeddings (before classifier head) for t-SNE.

        Parameters
        ----------
        x           : FloatTensor [N, F]
        edge_index  : LongTensor  [2, E]
        edge_weight : FloatTensor [E]  Optional conversation-time weights.

        Returns
        -------
        torch.Tensor  [N, 32]
        """
        self.eval()
        with torch.no_grad():
            x = self.gat1(x, edge_index, edge_attr=edge_weight)
            x = self.bn1(x)
            x = F.elu(x)
            x = self.gat2(x, edge_index, edge_attr=edge_weight)
            x = self.bn2(x)
            x = F.elu(x)
            x = self.gat3(x, edge_index, edge_attr=edge_weight)
            x = self.bn3(x)
            x = F.elu(x)
        return x


# ── BaselineMLP ────────────────────────────────────────────────────────────────

class BaselineMLP(nn.Module):
    """Feed-forward MLP baseline — identical features, no graph structure.

    Architecture
    ------------
    Linear(num_features → 256) → BN → ReLU → Dropout(0.3)
    Linear(256 → 128)          → BN → ReLU → Dropout(0.3)
    Linear(128 → 64)           → BN → ReLU → Dropout(0.3)
    Linear(64 → num_classes)
    LogSoftmax

    Parameters
    ----------
    num_features : int
    num_classes  : int  (default 6)
    dropout      : float (default 0.3)
    """

    def __init__(self, num_features: int, num_classes: int = 6, dropout: float = 0.3):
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
        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming initialisation for all Linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor = None,
        edge_weight: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward pass – *edge_index* and *edge_weight* are accepted but ignored.

        Kept for API compatibility with TrafficGNN so train.py and evaluate.py
        can call both models with the same signature.

        Parameters
        ----------
        x           : FloatTensor [N, F]
        edge_index  : ignored
        edge_weight : ignored

        Returns
        -------
        torch.Tensor  [N, num_classes]  log-probabilities.
        """
        return F.log_softmax(self.net(x), dim=1)


# ── Factory ────────────────────────────────────────────────────────────────────

def get_model(
    model_type: str,
    num_features: int,
    num_classes: int = 6,
    dropout: float = 0.3,
) -> nn.Module:
    """Return an initialised model.

    Parameters
    ----------
    model_type   : str   'gnn' → TrafficGNN  |  'mlp' → BaselineMLP
    num_features : int   Input feature dimension.
    num_classes  : int   Output classes (default 6).
    dropout      : float Dropout rate (default 0.3).

    Returns
    -------
    nn.Module

    Raises
    ------
    ValueError  If *model_type* is not 'gnn' or 'mlp'.
    """
    if model_type == "gnn":
        return TrafficGNN(num_features, num_classes, dropout)
    if model_type == "mlp":
        return BaselineMLP(num_features, num_classes, dropout)
    raise ValueError(f"Unknown model_type '{model_type}'. Choose 'gnn' or 'mlp'.")


# ── Quick sanity check ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    N, F, C = 100, 54, 6
    x       = torch.randn(N, F)
    ei      = torch.randint(0, N, (2, 300))
    ew      = torch.rand(300)   # UPGRADED v2: synthetic edge weights

    gnn = get_model("gnn", F, C)
    mlp = get_model("mlp", F, C)

    print("=== TrafficGNN ===")
    print(gnn)
    out_gnn = gnn(x, ei, edge_weight=ew)
    print("Output shape:", out_gnn.shape)   # [100, 6]

    print("\n=== BaselineMLP ===")
    print(mlp)
    out_mlp = mlp(x, edge_weight=ew)        # edge_weight ignored by MLP
    print("Output shape:", out_mlp.shape)   # [100, 6]

    emb = gnn.get_embeddings(x, ei, edge_weight=ew)
    print("\nEmbeddings shape:", emb.shape)  # [100, 32]
