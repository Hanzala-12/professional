# Abstract

Graph Neural Networks (GNNs) have been proposed for network intrusion detection, but prior work constructs graph edges using feature-space similarity rather than real network topology — a methodological flaw that conflates graph signal with feature signal. We present a rigorous benchmark that addresses two fundamental evaluation flaws: (1) synthetic kNN edges that do not reflect real communication structure, and (2) transductive evaluation that allows test-to-test message passing.

We build a topological conversation graph from UNSW-NB15, connecting flows that share the same source IP, destination IP, destination port, and protocol — a real network topology signal derived from actual packet captures. We evaluate seven models (GAT, E-GraphSAGE, MLP, CNN1D, TabTransformer, Random Forest, XGBoost, LightGBM) under strict temporal evaluation: a 60/20/20 time-based split with inductive NeighborLoader inference that prevents test nodes from aggregating messages from other test nodes.

Experiments on UNSW-NB15 and CIC-IDS2017 with five seeds per model and Welch t-tests reveal [RESULT TO BE FILLED AFTER EXPERIMENTS]. We provide a complete ablation comparing: (A) MLP with no graph, (B) GAT with kNN edges (broken baseline), and (C) GAT with real conversation edges (proposed). Our evaluation infrastructure — time-based split, inductive evaluation, 5-seed significance testing — is released as a reusable benchmark for future GNN-based intrusion detection research.

**Keywords:** network intrusion detection, graph neural networks, conversation graph, temporal evaluation, inductive learning, UNSW-NB15

---

*Note: The bracketed result placeholder must be filled with the honest outcome of the ablation. If GAT beats MLP by >5% F1: report statistical significance. If not: frame as a rigorous negative result documenting conditions under which GNN does not help.*
