# LIMITATIONS

This file is append-only by project policy.
Do not remove prior limitations; only add new entries.

## Current documented limitations

1. CIC-IDS2017 Kaggle version has no real IPs or timestamps; graph edges are reconstructed synthetically.
2. CIC-IDS2017 contains duplicate rows and label noise.
3. CIC-IDS2017 uses legacy-era bot traffic and may not represent modern C2 behavior.
4. CIC-IDS2017 Friday test split is heavily skewed and exhibits temporal distribution shift.
5. Infiltration class is excluded from experiments due insufficient support.
6. Conversation graph requires real IP metadata, unavailable in some dataset variants.
7. NeighborLoader introduces approximation versus full-graph message passing.
8. Production deployment requires maintaining a real-time conversation index at line rate.
