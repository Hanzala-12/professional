# Related Work

## Graph Neural Networks for Intrusion Detection

### TFE-GNN (WWW 2023)

Proposed traffic feature embedding with GNNs for encrypted traffic classification. Constructs graphs from flow co-occurrence patterns. Evaluated on proprietary datasets without public reproducibility. Does not address temporal evaluation leakage.

*Citation:* [TFE-GNN, WWW 2023 — full citation to be added upon paper retrieval]

### E-GraphSAGE — Chang & Branco (2021)

"Graph-based solutions with residuals for intrusion detection with limited labeled training data."

Applies GraphSAGE to network intrusion detection using flow-level features. Constructs edges from network flow metadata. This is the primary prior-work baseline in our comparison. We re-implement E-GraphSAGE using the same architecture (two SAGEConv layers, ReLU, dropout) and evaluate it under our strict temporal protocol on UNSW-NB15.

*Citation:* Chang, W., & Branco, P. (2021). Graph-based solutions with residuals for intrusion detection with limited labeled training data. *[venue to be confirmed]*

### DE-GNN (Computer Networks 2024)

Dynamic edge GNN for network anomaly detection. Incorporates temporal edge features. Evaluated on UNSW-NB15 but uses random splits — temporal leakage not addressed.

*Citation:* [DE-GNN, Computer Networks 2024 — full citation to be added upon paper retrieval]

### MalDiscovery (Information Sciences 2023)

Graph-based malware traffic discovery using communication patterns. Focuses on malware families rather than multi-class intrusion detection. Uses real IP topology but does not compare against non-graph baselines under matched conditions.

*Citation:* [MalDiscovery, Information Sciences 2023 — full citation to be added upon paper retrieval]

---

## Positioning of This Work

This work differs from prior GNN-based IDS research in three ways:

1. **Real topology:** Edges are derived from actual `(srcip, dstip, dsport, proto)` conversation keys, not feature-space similarity.
2. **Inductive evaluation:** NeighborLoader prevents test-to-test message passing — a leakage that inflates reported performance in transductive baselines.
3. **Honest framing:** We report whichever result the ablation produces — positive or negative — with full statistical rigour.
