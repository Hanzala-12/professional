# Limitations Section

*This section must include all 8 documented limitations. Never remove any. Only append.*

---

## Limitations

This work has the following limitations, documented in the interest of honest science:

**1. CIC-IDS2017 synthetic topology.**
The Kaggle version of CIC-IDS2017 does not include real source IP, destination IP, or timestamp columns. Graph edges for CIC-IDS2017 experiments are reconstructed synthetically from row indices and file order. This means the conversation graph for CIC-IDS2017 does not reflect real network topology and should be interpreted as an ablation baseline only, not a valid topological signal.

**2. CIC-IDS2017 data quality.**
CIC-IDS2017 contains approximately 30-40% duplicate rows and an estimated 10-15% label noise, particularly in Web Attack sub-categories. Results on this dataset should be interpreted with caution.

**3. CIC-IDS2017 bot traffic age.**
The Bot class in CIC-IDS2017 uses 2011-era IRC-based bots. Modern C2 malware uses encrypted HTTPS channels, domain generation algorithms, and peer-to-peer protocols that produce fundamentally different flow statistics. Bot detection results on CIC-IDS2017 may not generalise to contemporary threats.

**4. CIC-IDS2017 temporal distribution shift.**
The Friday test split in CIC-IDS2017 is 65% PortScan with zero WebAttack samples. This severe temporal distribution shift means WebAttack F1 on the test set is structurally zero regardless of model quality. This is a dataset property, not a model failure.

**5. Infiltration class excluded.**
The Infiltration class is excluded from all experiments due to insufficient support (n=36 samples). No reliable evaluation metric can be computed with 36 samples across train/val/test splits.

**6. Real IP requirement.**
The conversation graph construction requires real IP addresses in the dataset. This is available in UNSW-NB15 but not in the Kaggle version of CIC-IDS2017. Datasets that anonymise or synthesise IP addresses cannot use the topological graph construction method proposed here.

**7. NeighborLoader approximation.**
NeighborLoader samples a fixed number of neighbours per hop rather than aggregating over the full neighbourhood. This introduces approximation error relative to full-graph message passing. The approximation is necessary for inductive evaluation at scale but means reported GNN performance is a lower bound on what full-graph inference would achieve.

**8. Production deployment complexity.**
Deploying the conversation-graph GNN in a production network monitoring system requires maintaining a real-time conversation index that maps each new flow to its conversation key and retrieves the hub node for edge construction. At line rate (10+ Gbps), this requires efficient data structures (hash maps with TTL expiry) and introduces latency that must be benchmarked against the <100ms requirement documented in this work.
