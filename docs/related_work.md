# Related work and novelty positioning

Verified on 19–22 Nov 2026 (arXiv/ACM/Springer pages opened). See `references.bib`.

## Citations in the legacy proposal (idea.pdf)

| Proposal citation | What we found |
|---|---|
| FedSGN | Exists (arXiv:2611.10718). The first author is J. Liu, not "Xiu et al." |
| FedAdapt-CAD | Exists (ICNC 2026). |
| DTFL | Exists (arXiv:2601.01701). The real authors are Belay, Rasheed and Salvo Rossi, not the authors given in the proposal. |
| Rahmati 2025 | Exists (Informatics 12(3):62). |
| **FedGuard (IoT-J 2026), RobustFedGuard (TIFS 2026), FedContIU (IoT-J 2026)** | **Not found. Treat as hallucinated and do not cite.** |

## Closest prior work and how we differ

| Work | What it does | Difference from ours |
|---|---|---|
| GDN (Deng & Hooi, AAAI 2021) | Centralised learned top-k sensor graph. | The official code normalises errors with test-set median/IQR, and the 'best' setting picks the threshold with test labels (`evaluate.py`, `util/data.py`). We use validation statistics only. |
| FL-STAM (Wang et al., ADMA 2025, LNAI 16197) | Federated spatio-temporal attention on SWaT and others. | All parameters, graph and attention included, are shared. Nothing is kept local. |
| Tursucular et al. (arXiv:2602.13485, under review) | **Vertical** FL on HAI 23.05 with clients P1–P3 and a GAT on the server. RCA: AC@1 0.76, AC@2 0.94. | We do **horizontal** FL (same schema at different sites). The graph stays at the clients, not at the server. |
| Mohanty et al. (arXiv:2602.21928) | Vertical-FL RCA with differential privacy. | HAI results are not reported in v1. |
| **AutoFed (Zhao et al., arXiv:2512.24625)** | Personalised federated **traffic prediction** that keeps every node-dependent parameter private, including the AGCRN node embeddings. | **This is the closest mechanism.** "Private node embeddings" is therefore NOT a new mechanism. Our differences: (i) the domain is ICS anomaly detection with per-site calibration, (ii) we quantify topology leakage, (iii) we show that the cost of privatising the graph depends on the architecture (GDN degrades, ST-GNN does not), (iv) we evaluate process-level localisation. |
| Galal (arXiv:2608.15761, Aug 2026) | Edge-IIoTset "0"/"0.0" artifact. Four columns are perfect separators (dns.qry.name.len, mqtt.conack.flags, mqtt.protoname, mqtt.topic) and three http columns are partial (reverse direction). Corrected macro-F1 is about 0.95. | Our audit independently confirms the four columns and adds **mqtt.msg** (not mentioned by Galal). We also quantify the effect on unsupervised and federated AE pipelines. |
| Fu et al. (CCS 2025); Nguyen-Cong et al. (arXiv:2604.21094) | Topology-inference attacks on centralised GNNs, and on spectral embeddings shared in federated graph learning. | Neither measures topology leakage from the parameters of federated sensor-graph anomaly detectors. |

## Defensible claims (phrase conservatively; numbers from results/tables)

Three datasets from two plants: HAI 21.03 (6 clients, 50 attacks), HAI 23.05 (8 clients, 52 attacks) and BATADAL (C-Town water network, 4 quarterly clients, 7 + 7 attacks, hourly). Triples of numbers below are given as 21.03 / 23.05 / BATADAL.

Nothing was tuned on 23.05 or BATADAL. BATADAL uses a window of 24 h and 5 local epochs, fixed before any run.

Every comparison behind a claim is listed side by side in `replication_three_datasets.md` and `tuned_three_datasets.md`.

1. *To our knowledge*, the first quantitative study of **plant-topology leakage** in horizontally federated ICS anomaly detection.
   - **Ground truth:**
     - HAI: documented loops. An attacker that ignores names scores 0.5, but a fixed name heuristic (same loop number, +0.5 same letter) scores 0.580 / 0.657 (`name_baseline.md`). Use it as the HAI baseline.
     - Loop-level bootstrap 95% CIs are wide (raw data [0.523, 0.839] / [0.591, 0.840] / [0.409, 0.774]); differences of a few hundredths are noise.
     - BATADAL: the CTOWN.INP control rules. Tag numbers already reveal part of the topology, so the name-number attacker scores 0.686 and is the baseline there.
   - **With the same cosine attacker, forecasters that share sensor-indexed weights leak about as much as raw-data correlation** (with the strongest attacker, raw data leak more on HAI):
     - GRU: 0.674 / 0.696 / 0.647.
     - MLP: 0.672 / 0.720 / 0.651.
     - GRU output layer alone: 0.748 / 0.762 / 0.746 (block chosen with labels, upper value; MLP output layer 0.704 / 0.664 / 0.669).
     - Raw data: 0.671 / 0.701 / 0.582.
     - On BATADAL, only the output layer clearly exceeds the name-number baseline.
   - **Secure aggregation does not help.** The aggregate-only attacker gives GRU 0.669 / 0.698 / 0.646 and MLP 0.690 / 0.723 / 0.650. The sensor-indexed weights are part of the global model, which every client also receives.
   - **Stronger attackers add little** (`topology_attacks.md`):
     - On HAI, at most a few points (largest gain: MLP 21.03, 0.672 → 0.705).
     - The learned attacker is strong on raw data (0.798 / 0.770 / 0.718), so the attacker itself works.
     - Exception: the post-hoc block-wise learned attacker on BATADAL reaches GRU 0.708 vs 0.634 for the fold-wise ensemble.
     - Report the numbers as "against the tested attackers". Gradient inversion is untested.
2. **The best detectors leak the most.** The best detector is always a shared forecaster: GRU 0.547 on 21.03, MLP 0.354 on 23.05, GRU 0.704 on BATADAL.
   - It is significantly better than the private ST-GNN on all three datasets: +0.140 / +0.096 / +0.204.
3. **The cost of keeping the sensor-indexed parameters private is NOT universal.**
   - **GRU** (tuned): −0.140 / −0.096 / −0.004. The first two have p < 0.01; BATADAL is not significant.
   - **On BATADAL,** the private GRU even keeps its gain over local-only training (+0.044, p = 0.001).
   - **Graph models:** the cost is small or zero on all datasets. On BATADAL, ST-GNN FedPG is significantly *better* than FedAvg (+0.012).
   - **The validation loss does not predict the cost** (`privacy_cost_vs_validation.md`). Under FedPG, the GRU's validation MSE changes by +44.8% / +2.8% / +60.5%, while AUC-PR changes by −0.172 / −0.107 / −0.006. The cost must be measured with labelled attacks.
4. **When the topology must stay private, a tuned private GRU is a strong default.**
   - **No private graph model beats it in AUC-PR:**
     - ST-GNN FedPG: −0.003 / −0.017 / −0.203 (BATADAL significant).
     - Hybrid FedPG: +0.032 / +0.006 / −0.051 (BATADAL significant).
   - **Graph-model advantages appear on HAI only:**
     - **Calibration** (`calibration_sites.md`). On HAI, the private and local GRU have sites whose validation threshold fails: point-wise FPR > 0.2 at 6/18 and 8/24 sites for the tuned private GRU, and at 9/18 and 11/24 for the local GRU. **GDN FedPG also fails (9/18, 19/24); GRU-PG FedPG, ST-GNN and the hybrid never fail** (maximum site FPR of ST-GNN FedPG is 0.004 and 0.002). The failure is model-specific, not recurrent-vs-graph. Failures concentrate in 2 of 6 (21.03) and 3 of 8 (23.05) clients. On BATADAL, no detector has a failing site.
     - **AUC-ROC on HAI 21.03:** ST-GNN FedPG and both hybrid variants beat the private GRU (0.838 vs 0.784, p = 0.004). Hybrid local also beats it in AUC-PR on 21.03 (+0.041, p = 0.022).
     - **Better localisation on 21.03** (AC@1 0.973 vs 0.886).
     - **Lower event recall** than the private GRU, in exchange. Restricted to sites with FPR ≤ 0.2, the private GRU's event recall falls from 0.850 to 0.775 (21.03) and from 0.597 to 0.504 (23.05), still above ST-GNN FedPG (0.618 / 0.349).
     - The 0.2 cut-off was chosen after inspecting the per-site results.
5. **Process-level localisation for horizontal FL (HAI 21.03 only).** ST-GNN FedPG reaches AC@1 0.973, against 0.68 for "always P1" and 0.32 for random.

**Corrected after more datasets and fair tuning (do NOT claim):**
- "Graph models beat the GRU when the topology must stay private." This held only against the untuned private GRU on 21.03. It disappeared after tuning and reversed on BATADAL.
- "Privatising the graph has a small but significant cost for ST-GNN." This held only on 21.03 and reversed on BATADAL.
- "Keeping sensor-indexed parameters private costs about 0.1 AUC-PR." True for the GRU on HAI only.
- "A site can check the privacy cost on its validation data." Not supported (six configurations).
- "On HAI a name-only attacker scores 0.5." Wrong: a name heuristic reaches 0.580 / 0.657.
- "Private graph detectors remain calibrated." Wrong for GDN FedPG.
- "Equal tuning." Budgets differed; say "a common validation-only search".
- "Graph models raise 3–4× fewer false alarms than the private GRU." This compared *false-alarm episodes per hour*, which hides sites that alarm almost continuously: one long alarm counts as one episode. Report the per-site point-wise FPR (`calibration_sites.md`) instead.

## Why ToN-IoT (listed in the proposal) is not used

Source: `experiments/audit_toniot.py` → `results/tables/toniot_audit.md`, processed IoT telemetry, 7 devices. Classifier: HistGradientBoosting, random stratified 70/30 split, 3 seeds.

- **No multivariate sensor matrix.** The data are 7 separate per-device files with 2–4 heterogeneous features each. Only 29,717 of 400,544 timestamps (7.4%) appear in all devices. Without a sensor graph, the topology-leakage question cannot be posed at all.
- **No attack signal in some device values.**
  - Values-only AUC is about 0.50 for Fridge, Motion_Light and Thermostat, and 0.65–0.89 for the other devices.
  - Timestamp-only AUC is 0.998–0.999 on every device; time-of-day alone gives 0.76–0.84.
  - Labels follow network-attack time windows, not abnormal sensor behaviour.
- **Data quality.**
  - Exact duplicate rows: 65% in Garage_Door and 51% in Motion_Light.
  - Blank rows (no timestamp) labelled normal: 21,335 in Garage_Door and 4,621 in Thermostat. They were dropped before the analysis.
- **Not a reason for exclusion:** there are about 23 days of normal-only history before the first attack, so the amount of data is not the problem.
- **Scope:** the network-traffic part of ToN-IoT was not audited. Edge-IIoTset covers that data type.

**Not claimed:**
- the best detector: forecasters with shared sensor-indexed weights are best (GRU 0.547 on 21.03; MLP 0.354 on 23.05);
- a formal upper bound on leakage (gradient-inversion style attacks are untested);
- a new personalisation mechanism (AutoFed already has one);
- data from different organisations;
- robustness to adaptive attacks: ALIE was ineffective in our setting, so robustness to it is untested.
