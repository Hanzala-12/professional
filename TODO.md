# TODO — Encrypted Network Traffic GNN Project
> Generated from Master Prompt v3.0 | Post three-AI evaluation synthesis
> True current score: 4/10 → Target: 8/10

---

## How to use this file
- Work sprints in order — do not start Sprint 2 until all Sprint 1 `[fix]` tasks are done
- Check off tasks with `[x]` as you complete them
- Paste this entire file at the start of every AI session alongside the master prompt
- Never remove a limitation — only add new ones

---

## Sprint 1 — Fix the graph & evaluation `weeks 1–2`
> These are the two fatal flaws. Nothing else matters until these are fixed.

### Dataset
- [x] `[new]` Download UNSW-NB15 via kagglehub
  ```python
  import kagglehub
  path = kagglehub.dataset_download("mrwellsdavid/unsw-nb15")
  ```
- [x] `[new]` Inspect UNSW-NB15 columns — confirm present: `srcip, sport, dstip, dsport, proto, dur, sbytes, dbytes, label, attack_cat` + 40 flow features
- [x] `[new]` Write `preprocess_unsw.py` — normalise columns, encode `attack_cat` to integer labels, fit `StandardScaler`, save scaler and encoder artifacts
- [x] `[new]` Confirm time column is real timestamps, not synthesized — sort by timestamp, verify Mon < Tue < Wed < Thu < Fri order exists

### Real graph construction (Flaw 1)
- [x] `[fix]` Delete all kNN / cosine similarity edge construction from `graph_builder.py`
- [x] `[fix]` Write `build_conversation_graph(df)` in `graph_builder.py`
  - Node = one network flow
  - Edge = flows sharing the same `(srcip, dstip, dsport, proto)` conversation key
  - Use star topology within each conversation (all flows connect to first flow bidirectionally)
  - No synthesized IPs. No kNN. No feature-space similarity.
  ```python
  df['conv_key'] = (df['srcip'].astype(str) + '_' +
                    df['dstip'].astype(str) + '_' +
                    df['dsport'].astype(str) + '_' +
                    df['proto'].astype(str))
  ```
- [x] `[fix]` Verify edges with a sanity check — print 5 sample edges, manually confirm they connect flows from the same TCP/UDP session
- [x] `[fix]` Handle isolated nodes (conversations with only 1 flow) — these are valid, GAT handles them via self-loops

### Inductive evaluation (Flaw 2)
- [x] `[fix]` Replace transductive test graph with `NeighborLoader` from PyG
  ```python
  from torch_geometric.loader import NeighborLoader
  test_loader = NeighborLoader(
      train_graph,
      num_neighbors=[10, 5],
      input_nodes=test_mask,
      batch_size=512,
      shuffle=False
  )
  ```
- [x] `[fix]` Write unit test: build graph with 1 test node, assert it only samples training neighbors, never other test nodes
- [x] `[fix]` Update `evaluate.py` to iterate `test_loader` batches instead of full-graph forward pass
- [x] `[fix]` Confirm single-flow inference works — classify one flow in isolation, assert no crash, assert output is a valid class prediction

### Time-based split on UNSW-NB15
- [x] `[eval]` Sort UNSW-NB15 by real timestamp column
- [x] `[eval]` Split: train = first 60%, val = next 20%, test = last 20% — no random shuffle
- [ ] `[eval]` Confirm SMOTE is applied to training split only — never touches val or test features
- [x] `[eval]` Print class distribution for each split — document any temporal class imbalance found

---

## Sprint 2 — Performance & prior work `week 3`

### Focal loss for minority class detection
- [x] `[fix]` Implement `FocalLoss` class in `train.py`
  ```python
  class FocalLoss(nn.Module):
      def __init__(self, alpha, gamma=2):
          super().__init__()
          self.alpha = alpha
          self.gamma = gamma
      def forward(self, inputs, targets):
          ce = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
          pt = torch.exp(-ce)
          return (((1 - pt) ** self.gamma) * ce).mean()
  ```
- [x] `[fix]` Compute class weights from training labels
  ```python
  counts = torch.bincount(train_labels)
  alpha = 1.0 / counts.float()
  alpha = alpha / alpha.sum()
  ```
- [ ] `[eval]` Re-run GNN with focal loss — target Bot/minority F1 > 0.15 (up from 0.011)

### E-GraphSAGE prior work baseline
- [x] `[new]` Implement `EGraphSAGE` in `model.py`
  ```python
  from torch_geometric.nn import SAGEConv
  class EGraphSAGE(nn.Module):
      def __init__(self, in_channels, hidden, out):
          super().__init__()
          self.conv1 = SAGEConv(in_channels, hidden)
          self.conv2 = SAGEConv(hidden, out)
      def forward(self, x, edge_index):
          x = F.relu(self.conv1(x, edge_index))
          x = F.dropout(x, p=0.5, training=self.training)
          return self.conv2(x, edge_index)
  ```
- [ ] `[eval]` Run E-GraphSAGE on UNSW-NB15, 5 seeds, same splits as all other models
- [ ] `[eval]` Run E-GraphSAGE on CIC-IDS2017, 5 seeds
- [x] `[write]` Add citation: Chang & Branco 2021 — "Graph-based solutions with residuals for intrusion detection"

### Full experiment runs
- [ ] `[eval]` Run all 7 models on UNSW-NB15 — 5 seeds each = 35 runs
- [ ] `[eval]` Run all 7 models on CIC-IDS2017 with conversation graph — 5 seeds each = 35 runs
- [ ] `[eval]` Run mandatory ablation — 3 conditions × 2 datasets × 5 seeds
  - Condition A: MLP with no graph (node features only)
  - Condition B: GAT with kNN graph (broken baseline — keep as negative example)
  - Condition C: GAT with real conversation graph (proposed fix)
- [ ] `[eval]` Benchmark inference latency — time single-flow classification end-to-end, must be under 100ms

---

## Sprint 3 — Pipeline & reproducibility `week 4`

### Single-command pipeline
- [x] `[fix]` Write `run_all.py` as the single entry point
  ```bash
  python run_all.py \
    --dataset unsw_nb15 \
    --model all \
    --seeds 42 43 44 45 46 \
    --split_mode time \
    --eval_mode inductive
  ```
- [ ] `[fix]` Remove all manual runtime patches from the notebook — fix source files directly, permanently
- [ ] `[fix]` Confirm `git clone` + one command produces all results on a clean machine
- [x] `[fix]` Write unit tests
  - Conversation edges are correct (same 5-tuple = connected)
  - No self-loops unless explicitly added
  - No test-to-test message passing
  - Inductive eval produces valid predictions for isolated single flows

### Results tables (must produce all four)
- [ ] `[eval]` **Table 1 — Main results**
  - 7 models × 2 datasets × 5 seeds
  - Columns: Model, Macro F1 mean±std, 95% CI, Accuracy, Bot F1, p-value vs MLP baseline

- [ ] `[eval]` **Table 2 — Graph ablation**
  - MLP (no graph) vs GAT (kNN broken) vs GAT (conversation real) vs E-GraphSAGE
  - On both datasets

- [ ] `[eval]` **Table 3 — Conversation density**
  - Min flows per conversation: 2, 5, 10, 20
  - How sparsity of conversation graph affects GNN F1

- [ ] `[eval]` **Table 4 — Prior work comparison**
  - E-GraphSAGE vs GAT (conv) on UNSW-NB15
  - Same split, same seeds, same evaluation protocol

### Update repo
- [ ] `[fix]` Update `requirements.txt` with all dependencies and pinned versions
- [ ] `[fix]` Update `README.md` with real results from both datasets
- [ ] `[fix]` Add `LIMITATIONS.md` — never remove any documented limitation, only append

---

## Sprint 4 — Write-up & submission `week 5`

### Paper writing
- [ ] `[write]` Write research question
  > "Does real communication topology provide meaningful graph signal for GNN-based network intrusion detection under strict temporal evaluation?"

- [ ] `[write]` Write abstract (250 words max)
  - Problem, approach, two datasets, key result (honest), contribution

- [ ] `[write]` Write related work — cite all four
  - TFE-GNN (WWW 2023)
  - E-GraphSAGE — Chang & Branco (2021)
  - DE-GNN (Computer Networks 2024)
  - MalDiscovery (Information Sciences 2023)

- [ ] `[write]` Write limitations section — include all 8 documented limitations, never fewer

- [ ] `[write]` Frame the result honestly — pick whichever applies after ablation
  - **If GAT beats MLP by >5% F1:** "Conversation-graph GAT outperforms MLP baselines on both datasets with statistical significance (Welch t-test, p<0.05)"
  - **If GAT does not beat MLP:** "We provide a rigorous benchmark showing flow-level GNNs do not outperform simpler baselines under inductive temporal evaluation. We document the conditions under which GNN would be expected to help."
  - Either result is publishable. Do not manufacture a positive result.

### Submission
- [ ] `[write]` Upload to arXiv — category: cs.CR (Cryptography and Security)
- [ ] `[write]` Submit to MDPI Sensors or IEEE Access (open access, good fit)
- [ ] `[write]` If GAT clearly beats MLP: consider IEEE TIFS submission

---

## Known limitations (never remove, only append)

1. CIC-IDS2017 Kaggle version has no real IPs or timestamps — graph edges reconstructed synthetically
2. CIC-IDS2017 contains 30-40% duplicate rows and ~10-15% label noise
3. CIC-IDS2017 uses 2011-era IRC bots, not modern C2 malware
4. CIC-IDS2017 Friday test set is 65% PortScan, zero WebAttack — temporal distribution shift
5. Infiltration class excluded from all experiments (n=36, insufficient)
6. Conversation graph requires real IP addresses — unavailable in some dataset versions
7. NeighborLoader introduces approximation error vs full-graph inference
8. Production deployment requires real-time conversation index maintenance at line rate

---

## What must never change

These are correct and must be preserved in every version of the project:

- Time-based split (not random) — this is the honest evaluation protocol
- 5 seeds per model with Welch t-tests and 95% CI — this is paper-grade rigour
- 7-model comparison — comprehensive baseline coverage
- Documented limitations section — honest science
- The temporal bias finding from CIC-IDS2017 — this is a real dataset contribution

---

## Scoring tracker

| Milestone | Score |
|---|---|
| Current state (fake graph, transductive eval, 1 dataset) | 4/10 |
| After Sprint 1 (real graph + inductive eval) | 6/10 |
| After Sprint 2 (focal loss + E-GraphSAGE + full runs) | 7/10 |
| After Sprint 3 (two datasets + all tables + single command) | 8/10 |
| After Sprint 4 (write-up + arXiv) | 8.5/10 |
| With third dataset or journal acceptance | 9/10 |

---

## Instructions for any AI reading this file

1. **Never** suggest kNN on tabular features as graph edges — this is the bait-and-switch flaw
2. **Never** allow test-to-test message passing — all evaluation must use `NeighborLoader`
3. **Always** ask which dataset is being worked on — UNSW-NB15 (real IPs) vs CIC-IDS2017 (no real IPs)
4. **Always** prioritise correctness of graph topology over code elegance
5. **If** the ablation shows GAT does not beat MLP even with real edges — say so clearly and help frame it as an honest negative result
6. **Do not** praise work beyond what it has earned — current score is 4/10
7. **Protect** the evaluation infrastructure (time split, 5 seeds, Welch tests, 95% CI) — it is the best part of the project
