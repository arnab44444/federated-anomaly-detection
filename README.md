# FedPG: Federated ICS Anomaly Detection with Client-Private Learned Sensor Graphs

Research code for horizontally federated anomaly detection on industrial control system (ICS)
sensor data on three datasets from two plants: HAI 21.03 and HAI 23.05 (an industrial process testbed) and
BATADAL (the C-Town water distribution network). It also includes a leakage-audited evaluation on
Edge-IIoTset and suitability audits of ToN-IoT (and why Tennessee Eastman was not used).

All numbers come from `results/` and are produced by the scripts below.
`experiments/analyze.py` builds every table and figure, and `main.ipynb` only displays them.

## 1. Research question

Can sites that run the same kind of plant train an anomaly detector together without sharing
raw sensor data or their learned plant topology? Can that detector also say which process is
under attack?

## 2. Method (FedPG ST-GNN)

| Stage | What it does |
|---|---|
| Clients | HAI 21.03 `train1..3`, each split into 2 contiguous periods, giving **6 clients**. They share one sensor schema but cover different operating periods. This is simulated, natural non-IID data, not physically different plants. |
| Normalisation | Federated pooled mean and std, computed from per-client (count, Σx, Σx²). Sensors that are constant over all training data are dropped (22 of 79). |
| Model | **ST-GNN**: per-sensor strided temporal CNN with a linear skip → GDN-style graph attention over a *learned* top-k sensor graph (node embeddings) → node output modulated by the embedding → **residual** forecast of x_t − x_{t−1}. |
| Federated training | **FedPG**: the node embeddings (the learned sensor graph, 3,648 parameters) never leave a client. All other parameters are aggregated with FedAvg, or with median, trimmed mean or multi-Krum. |
| Scoring | Per-sensor \|error\| → robust normalisation with the median and IQR of the client's *own validation* errors → max over sensors → 5-step causal moving average. |
| Threshold | Maximum validation score, fixed before any test data is seen. |
| Localisation | Mean normalised error per sensor over an attack event → max per process (P1–P4) → rank. Scored as AC@k against HAI's `attack_P1/P2/P3` labels (HAI 21.03 only). |
| Third dataset (other plant) | **BATADAL** (`--dataset batadal`, `src/data/batadal.py`): C-Town water network, hourly. One normal year is split into 4 quarterly clients. The tests are dataset04 and the test set, with 7 + 7 attacks. Labels come from the published attack timelines, because the files label only part of the attacks. The ground truth is the `[CONTROLS]` of CTOWN.INP (tank level → pumps/valve). Tag numbers reveal part of the topology, so a name-number attacker is the baseline. Fixed a priori: window 24 h, 5 local epochs, all windows per round. |
| Second dataset | **HAI 23.05** (`--dataset 23.05`): `hai-train1..4` → 8 clients, `hai-test1..2` with 52 attacks. The labels come from separate files; `label-test2.csv` has timestamps truncated to the minute, so rows are aligned by position after a per-row minute check. The 7 DCS points `x100x_*` are boiler (P1) points and are renamed `P1_x100x_*`. Same protocol and hyper-parameters; nothing is tuned on 23.05. There are no per-process labels, so no localisation. |

## 3. Experiments

| Script | Content |
|---|---|
| `experiments/run_hai.py --suite main` | No-model baselines (z-score, persistence), Isolation Forest, MLP/GRU forecasters, USAD, GDN, ST-GNN with FedAvg / FedProx / FedPG / local-only / centralised. 3 seeds. |
| `--suite ablation` | Removes in turn: the conv temporal encoder, graph message passing, and residual forecasting. Score smoothing and robust normalisation are ablated at evaluation time. |
| `--suite robust` / `robust2` | 1 of 6 (or 2 of 6) clients are Byzantine (sign-flip, Gaussian, ALIE). Aggregators: FedAvg, median, trimmed mean, multi-Krum. Each has an attack-free reference evaluated on the same benign clients. Note: with K=6 and β=1/3, trimmed mean equals the median. |
| `--suite scarce` | Data-scarce sites: each client keeps only 1 h or 4 h of normal history. Compares local, FedAvg and FedPG for GRU, GRU-PG and ST-GNN. |
| `experiments/run_leakage.py [--dataset 23.05]` | Topology leakage. An honest-but-curious server reconstructs sensor similarity from uploads. The ground truth is the documented cross-device control-loop pairs: 45 in 21.03; 38 in 23.05, where six undocumented DCS setpoints and name-guessable pairs are excluded. A name-only attacker scores AUC 0.5. Configurations: ST-GNN, GRU-PG, MLP and the plain GRU (FedAvg, private output layer, private input and output weights). Detection results go to `results/hai*/main` if they are not already there. |
| `experiments/attack_topology.py` | Stronger attackers on the saved server views (CPU): centred cosine, all-client ensemble, and a leave-one-loop-out learned attacker with partial knowledge (fold-wise AUC), and an aggregate-only attacker on the FedAvg aggregate of the last round (the secure-aggregation view), on both datasets. |
| `experiments/name_baseline.py` | Name-only baselines for loop-AUC (same loop number / + same letter; BATADAL tag-number distance) and loop-level bootstrap CIs for these baselines and raw data (CPU). Writes `results/tables/name_baseline.md`. |
| `experiments/run_leakage.py --record-full` | Also stores the complete last-round server view (global model, every upload, initial private values) in `results/<leakage dir>/full/` for the whole-model attackers. GDN and the hybrid are included in the leakage configurations. |
| `experiments/attack_inversion.py --dataset <ds> [--dp] [--table]` | Gradient inversion (cosine matching, Geiping et al.) and a data-free model-query (Jacobian) attack on the full server views; under FedPG the attacker uses the initial private values. Includes a sanity check on the exact gradient of a known real batch. `--dp` attacks the DP sweep. Writes `results/tables/inversion_attacks.md`. |
| `experiments/attack_fedpg_joint.py --dataset <ds> [--table]` | Stronger FedPG attacker for GRU + FedPG: joint gradient inversion over data and private parameters, Jacobian attack with the estimated private parameters, same-run initial-value reference and an oracle with the true private parameters; sanity check on a known batch. `FEDAD_FORCE_CPU=1 FEDAD_THREADS=3` runs on the CPU. Writes `results/tables/fedpg_joint_attack.md`. |
| `experiments/attack_fedpg_multiround.py --train / --attack --dataset <ds>`, `--table` | Re-runs GRU + FedPG with every round recorded (checked bit-exact against the stored run) and attacks it with a joint inversion over the last 1 or 5 rounds; oracle with the true last-round private values. Writes `results/tables/fedpg_multiround_attack.md`. Train and attack in separate invocations (the attack disables cuDNN). |
| `experiments/paired_leakage_bootstrap.py` | Paired loop-level bootstrap of leakage differences (model attackers vs. raw-data and name references), equivalence margin ±0.05 fixed in advance. Writes `results/tables/paired_leakage.md`. |
| `experiments/name_conditional_leakage.py` | Loop-AUC among pairs with the same name score (leakage beyond tag names), loop bootstrap. Writes `results/tables/name_conditional_leakage.md`. |
| `experiments/run_revision_gpu.py --group residual|fairness --dataset <ds>` | Second-revision GPU runs (executed on Kaggle): residual-forecast experiment (GRU / GRU-PG with and without residual) and baseline-fairness references (default MLP, GRU-PG, USAD; USAD with the last round). Writes `results/<ds>/revision/`. |
| `experiments/analyze_revision_gpu.py` | Analysis of the runs above and of the MLP / GRU-PG re-tuning (`run_tuning.py`). Writes `results/tables/revision_residual.md` and `revision_fairness.md`. |
| `experiments/calibration_diagnosis.py` | Diagnosis of the per-site calibration failures from the stored scores (extrapolation, level-shift signature, failures by architecture). Writes `results/tables/calibration_diagnosis.md`. |
| `experiments/run_dp.py --dataset <ds>` / `--table` | Client-level DP for GRU + FedAvg (clip + Gaussian noise per client, RDP accountant, 20 rounds, δ = 1e-5), z grid fixed a priori, FP32 (`FEDAD_NO_AMP=1` on the GPU). Writes `results/tables/dp_tradeoff.md`. |
| `experiments/rerun_scores.py --dataset <ds>` | Re-runs the configurations behind the manuscript tables to keep every per-step score (checked against the stored AUC-PR; BATADAL graph models are not bit-exact on the CPU and are flagged). |
| `experiments/bootstrap_events.py [--dataset <ds> \| --merge]` | Event-level bootstrap (attack events + 1 h / 1 day normal blocks, seeds resampled; B = 2000). Writes `results/tables/bootstrap_events.md`. |
| `experiments/run_confirmatory.py --dataset <ds>` / `--table` | Pre-specified confirmatory replication on seeds 3–7 (5 configurations, 15 Holm-corrected tests). |
| `experiments/multiple_comparisons.py` | Holm correction for every test reported in the manuscript, for all evidence tables and for the bootstrap family. Writes `results/tables/holm.md`. |
| `experiments/hyperparams.py` | Collects the hyper-parameters of every detector from the code into `paper_journal/hyperparams.json` (manuscript appendix). |
| `experiments/run_hai.py --dataset batadal --suite main` | The main suite on BATADAL (same methods as for 23.05; `adapt_batadal` sets the BATADAL window/epochs). |
| `experiments/run_hai.py --dataset 23.05 --suite main` | The main suite on HAI 23.05, without the centralised references and FedProx, plus the hybrid with the configuration selected on 21.03. |
| `experiments/audit_toniot.py` | ToN-IoT suitability audit (CPU only). For each device it checks the schema, timestamp overlap, duplicate and blank rows, and timestamp-only vs values-only AUC. It documents why the proposal's third dataset is not used. |
| `experiments/run_tuning.py` | Fair hyper-parameter selection by validation MSE only (test never scored) for GRU, GDN, ST-GNN, the hybrid ST-GNN-GRU, the private GRU (FedPG, input and output weights) and the local-only GRU, followed by 3-seed final runs. `--stage final --dataset 23.05` re-runs the 21.03-selected configurations unchanged on 23.05. |
| `--suite comm` | Uplink compression: int8 stochastic quantisation, and top-k (10% and 1%) with and without error feedback. Exact byte counts are recorded. |
| `experiments/run_edge.py` | Edge-IIoTset serialisation-leakage audit, then a federated AE (IID vs Dirichlet non-IID) on the corrected data. |
| `experiments/benchmark_efficiency.py` | Parameters, bytes per round (FedAvg and FedPG), BF16 vs FP32 step time, peak VRAM, and CPU/GPU latency for MLP, GRU, USAD, GDN, ST-GNN, GRU-PG and the hybrid. |
| `experiments/analyze_hai2305.py` | HAI 23.05 and BATADAL tables. It also builds side-by-side replication of every claim on all three datasets (default and validation-tuned configurations, operational metrics), and the validation-loss vs privacy-cost table. |
| `experiments/paper_figures.py` | `paper/figures/fig_tradeoff.pdf`: detection vs leakage for every configuration, all datasets. |

Metrics:

- **Threshold-free:** AUC-ROC and AUC-PR.
- **At τ:** precision, recall, F1, FPR, confusion matrix, event recall, mean detection delay, and false-alarm episodes per hour.
- **Reference only:** oracle best-F1 and point-adjusted F1. Both inflate scores (Kim et al., AAAI 2022), so no claim relies on them.
- **Statistics:** mean ± std over seeds. Paired t-tests over seeds, and Wilcoxon tests over the 50 attack events for localisation.

## 4. How to run

```bash
pip install -r requirements.txt            # install the CUDA build of torch first
python -m pytest -q tests                  # 41 unit tests (CPU; 4 need HAI 23.05, 5 need BATADAL)
python experiments/run_hai.py --suite main --seeds 0 1 2      # about 1.5 h on an RTX 3060
python experiments/run_hai.py --suite ablation --seeds 0 1 2
python experiments/run_hai.py --suite comm --seeds 0 1
python experiments/run_hai.py --suite robust --seeds 0 1 2
python experiments/run_hai.py --suite robust2 --seeds 0 1 2
python experiments/run_hai.py --suite scarce --seeds 0 1 2
python experiments/run_leakage.py --seeds 0 1 2
python experiments/run_tuning.py --stage search && python experiments/run_tuning.py --stage final --seeds 0 1 2
python experiments/run_leakage.py --dataset 23.05 --seeds 0 1 2
python experiments/run_hai.py --dataset 23.05 --suite main --seeds 0 1 2
python experiments/run_tuning.py --stage final --dataset 23.05 --seeds 0 1 2 --only gru_fedavg gdn_fedavg stgnn_fedpg stgnn_fedavg gru_fedpg_full gru_local gru_fedpg_head
python experiments/run_leakage.py --dataset batadal --seeds 0 1 2          # BATADAL is small: CPU is fine
python experiments/run_hai.py --dataset batadal --suite main --seeds 0 1 2
python experiments/run_tuning.py --stage final --dataset batadal --seeds 0 1 2 --only gru_fedpg_full gru_local stgnn_fedpg stgnn_fedavg
python experiments/attack_topology.py                         # CPU
python experiments/run_edge.py --seeds 0 1 2                  # about 10 min
python experiments/audit_toniot.py --seeds 0 1 2              # CPU, a few minutes
python experiments/benchmark_efficiency.py --force            # only on an idle GPU (skipped otherwise)
python experiments/analyze.py              # writes results/tables/*.md|csv and results/figures/*.png
python experiments/analyze_hai2305.py      # HAI 23.05 and cross-dataset replication tables
python experiments/build_notebook.py       # regenerates main.ipynb (results viewer)
python experiments/paper_figures.py        # paper/figures/fig_tradeoff.pdf (detection vs leakage)
```

Notes on running:

- **Resuming:** runs are skipped when their JSON file already exists, so an interrupted suite can simply be restarted.
- **Quick check:** `--rounds 1 --only stgnn_fedpg --out <tmp dir>`.
- **Environment switches:** `FEDAD_FORCE_CPU=1` forces CPU, `FEDAD_NO_AMP=1` turns off BF16 autocast, and `FEDAD_GPU_MEM_FRACTION=<0..1>` fixes the VRAM cap.
- **Shared GPU:** before every run the VRAM cap adapts. It is 20% (2.4 GB) when other processes hold more than 1.5 GB, and 90% otherwise. Batch sizes never change.

**GPU (RTX 3060, 12 GB):**

- All series stay resident on the GPU. Windows are zero-copy `unfold` views, so only the current batch is materialised.
- BF16 autocast is used. It is preferred over FP16 because it keeps the FP32 exponent range, so no GradScaler is needed and large z-scores cannot overflow.
- Peak VRAM stays far below 12 GB (see `results/tables/efficiency.md`).

## 5. Layout

```
src/config.py, utils.py          paths, device, AMP dtype, seeding, JSON I/O
src/data/hai.py                  HAI 21.03 / 23.05 loading, clients, federated moments, attack events
src/data/edge_iiot.py            Edge-IIoTset audit, cleaning, IID/Dirichlet partitions
src/data/windows.py, providers.py  GPU sliding windows and mini-batch providers
src/models/ts_models.py          ZScore, Persistence, MLP, GRU, USAD, GDN, ST-GNN
src/models/tabular.py            tabular AE, MLP classifier
src/fl/trainer.py                FedAvg/FedProx/FedPG/local engine with model selection
src/fl/aggregation.py, attacks.py, compression.py
src/eval/scoring.py, metrics.py, localization.py
src/hai_pipeline.py              train → per-client calibration → test → localisation
experiments/                     runnable experiment, analysis and notebook scripts
tests/                           unit tests
paper/                           manuscript draft (main.tex, IEEEtran; references.bib - entries marked VERIFY
                                 still need checking against the publisher pages); compile with pdflatex+bibtex
legacy/                          previous code and reports (contain invalid results; kept for history only)
```

## 6. Known limitations

- The clients are operating periods of a single plant, not independent organisations.
- HAI 21.03 only provides *process-level* attack labels, so localisation is evaluated per process (4 candidates), not per sensor. HAI 23.05 has no process labels at all.
- HAI 21.03 and 23.05 come from the same testbed. BATADAL is a different plant, but it is a simulation with hourly data, 14 test attacks and partly informative tag names. SWaT/WADI were not available.
- BATADAL data come from www.batadal.net: `BATADAL_dataset03.csv`, `BATADAL_dataset04.csv`, `BATADAL_test_dataset.zip` and `CTOWN.INP` (CC BY 4.0), stored in `data/batadal/`. The attack timelines are copied from `epyt_flow.data.benchmarks.batadal_data`, following Taormina et al. (2018).
- HAI 23.05 is not in the repository's zip (Git-LFS pointers only). The files were downloaded from the HAI GitHub repository and checked against the pointer SHA-256 into `data/hai/hai-23.05/`.
- `graph/boiler/phy_boiler.json` uses equipment names (TK01, PCV01, …) that do not map one-to-one to HAI 21.03 tags. A physical prior graph is therefore not used.
- Some GPU kernels are non-deterministic, so results are reproducible only up to small floating-point differences. For this reason every result is reported over several seeds.
