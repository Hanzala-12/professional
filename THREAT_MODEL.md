# THREAT MODEL
## Encrypted Network Traffic Malware Classification Using GNN

> **Document type:** Adversarial threat model and deployment context specification  
> **Audience:** Security engineers, academic reviewers, SOC architects

---

## 1. System Overview

This system classifies encrypted network traffic as benign or malicious using **flow-level metadata only** — no payload bytes, no decryption. It operates as a **passive network tap** connected to a NetFlow v9 / IPFIX collector at the enterprise perimeter.

```
 Border Router
      │  (IPFIX export after flow close)
      ▼
 NetFlow Collector  ──►  GNN Classifier  ──►  SOC Alert Queue
      │
   [No inline blocking. No payload access. Read-only tap.]
```

---

## 2. Deployment Context

| Property | Value |
|---|---|
| **Deployment site** | Enterprise perimeter / data center edge |
| **Data source** | NetFlow v9 or IPFIX — exported after session close |
| **Traffic encryption** | All traffic assumed TLS 1.3 (PFS enabled) |
| **Analysis latency** | ≤ 30 seconds after flow close |
| **Integration target** | SOC analyst triage queue |
| **Blocking capability** | None — detection and alerting only |
| **Sensor mode** | Passive tap (no traffic modification) |

---

## 3. Assets Being Protected

| Asset | Threat Impact if Compromised |
|---|---|
| Enterprise endpoints | Ransomware, data theft |
| Internal servers | Lateral movement, data exfiltration |
| Cloud workloads | C2 persistence, cryptomining |
| Network infrastructure | DDoS amplification, hijacking |

---

## 4. Threat Actors Modeled

| Threat Category | Example Behavior | Graph Signature | Detectable? |
|---|---|---|---|
| **C2 Callbacks** | Malware beaconing to fixed IP every N seconds | Dense repeated-conversation edges to single dst | ✅ Yes |
| **Botnet Traffic** | Coordinated flows from many hosts to C2 | Synchronized edge timing patterns | ✅ Yes |
| **Data Exfiltration** | Slow HTTPS drip to cloud endpoint | Abnormal conversation byte volume over time | ✅ Partial |
| **Lateral Movement** | Internal port scans, RDP spray | Star-topology graph shape from one src | ✅ Yes |
| **DoS / DDoS** | High-rate flows to victim | High packet-rate features + dense conversation | ✅ Yes |
| **Web Attacks** | SQLi, XSS over HTTP/S | Short-duration, repeated conversation to web server | ✅ Yes |
| **Infiltration** | Low-and-slow reconnaissance | Very sparse signal — limited detectability | ⚠️ Hard |

---

## 5. Attack Surface of the Classifier Itself

| Attack Vector | Description | Mitigation |
|---|---|---|
| **Adversarial flows** | Attacker crafts flows to evade classification | Adversarial training (future work) |
| **Model evasion** | Manipulate IAT / packet size to mimic benign | GNN sees conversation context, not single flow |
| **Data poisoning** | Inject false benign flows into training data | Out-of-scope (model retraining is offline) |
| **Model inversion** | Extract training data from model weights | Node features are aggregated stats, not raw IPs |
| **Replay attacks** | Replay old flows to mask new malicious activity | Timestamp-based edge window limits replay window |

---

## 6. What This System Does NOT Cover

| Out-of-Scope Threat | Reason |
|---|---|
| **Zero-day single-packet exploits** | No payload inspection possible |
| **Encrypted DNS tunneling** | Requires DNS log correlation (separate system) |
| **Insider threats with valid creds** | Traffic looks legitimate at flow level |
| **Covert channel in TLS headers** | Extremely subtle; single-flow analysis insufficient |
| **Real-time blocking** | This is a triage/detection tool only |
| **Endpoint visibility** | No host-based data; network-only view |

---

## 7. Privacy and Legal Compliance

### Why No Payload Inspection?

TLS 1.3 with Perfect Forward Secrecy (PFS) makes payload decryption infeasible at the network level without endpoint agents or key material. This system is **deliberately** designed within that constraint:

- ✅ **GDPR-compatible** — no user content is accessed
- ✅ **Deployable at any network chokepoint** without legal challenge
- ✅ **No wiretapping concerns** — only traffic metadata is processed
- ✅ **No IP addresses used as model features** — only behavioral statistics

### Data Minimization

| Column Category | Collected | Used as Feature |
|---|---|---|
| Source / Destination IP | Re-read for graph construction only | ❌ Never |
| Ports | Collected in processed CSV | ❌ Dropped before training |
| Timestamps | Re-read for edge time-window | ❌ Never |
| Payload bytes | Never collected | ❌ Never |
| Flow statistics (IAT, length, flags) | ✅ Yes | ✅ Yes |

---

## 8. Assumptions and Limitations

1. **CIC-IDS2017 dataset bias** — Trained on 2017 traffic patterns; C2 malware has evolved significantly since.
2. **Infiltration class** — Only ~36 samples in dataset; expect F1 < 65% for this class.
3. **30-second edge window** — Tuned for C2 beaconing; very slow exfiltration (hours) may be missed.
4. **Static deployment** — No online learning; model must be periodically retrained on fresh traffic.
5. **Single-network view** — Encrypted lateral movement between internal hosts may not appear at perimeter.

---

## 9. References

- Sperotto, A. et al. (2010). *An Overview of IP Flow-Based Intrusion Detection.* IEEE Communications Surveys & Tutorials.
- Veličković, P. et al. (2018). *Graph Attention Networks.* ICLR 2018.
- Sharafaldin, I. et al. (2018). *Toward Generating a New Intrusion Detection Dataset.* ICISSP.
- NIST SP 800-94: *Guide to Intrusion Detection and Prevention Systems (IDPS).*

---

*This threat model follows the STRIDE framework (Spoofing, Tampering, Repudiation, Information Disclosure, Denial of Service, Elevation of Privilege) as a structuring principle for adversarial analysis.*
