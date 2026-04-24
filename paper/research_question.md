# Research Question

> "Does real communication topology provide meaningful graph signal for GNN-based network intrusion detection under strict temporal evaluation?"

## Motivation

Prior work on GNN-based intrusion detection (TFE-GNN, E-GraphSAGE, DE-GNN) constructs graph edges using feature-space similarity (kNN on flow statistics) or co-occurrence heuristics. This conflates the graph signal with the feature signal — a model trained on kNN edges is essentially doing feature-space smoothing, not topology-aware reasoning.

UNSW-NB15 provides real IP addresses, real ports, and real Unix timestamps, enabling construction of a topologically grounded conversation graph where edges reflect actual network communication structure.

This work asks: when graph edges are derived from real network topology rather than feature similarity, does the GNN still outperform a featureless MLP baseline under strict temporal evaluation?

## Hypotheses

**H1 (positive):** GAT with real conversation edges outperforms MLP by >5% macro F1 on UNSW-NB15 under inductive temporal evaluation.

**H2 (null):** GAT with real conversation edges does not outperform MLP — the graph signal from conversation topology is insufficient to improve classification under strict temporal evaluation.

Either result is publishable. H2 would be a rigorous negative result documenting the conditions under which GNN is not expected to help for flow-level intrusion detection.

## Evaluation Criteria

- Primary metric: Macro F1 (handles class imbalance)
- Secondary: Bot F1 (hardest minority class)
- Statistical test: Welch t-test (unequal variance), p < 0.05
- Confidence intervals: 95% CI over 5 seeds
- Datasets: UNSW-NB15 (primary), CIC-IDS2017 (ablation)
