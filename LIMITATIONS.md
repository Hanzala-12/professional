# LIMITATIONS

This file is append-only by project policy.
**Never remove a prior limitation — only append new entries.**

---

## Documented Limitations

1. CIC-IDS2017 Kaggle version has no real IPs or timestamps — graph edges are reconstructed synthetically.
2. CIC-IDS2017 contains 30-40% duplicate rows and approximately 10-15% label noise.
3. CIC-IDS2017 uses 2011-era IRC bots, not modern C2 malware — bot detection results may not generalise.
4. CIC-IDS2017 Friday test set is 65% PortScan with zero WebAttack samples — severe temporal distribution shift.
5. Infiltration class is excluded from all experiments due to insufficient support (n=36).
6. Conversation graph requires real IP addresses — unavailable in some dataset versions (e.g., CIC-IDS2017 Kaggle).
7. NeighborLoader introduces approximation error versus full-graph message passing inference.
8. Production deployment requires maintaining a real-time conversation index at line rate.
