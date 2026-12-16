Event-level bootstrap (attack events and 1-h / 1-day normal chunks resampled with replacement, seeds resampled per configuration, B = 2000). Same data replicate for both sides of a comparison. Common grid = time steps scored by every configuration (differences to the table values come only from the first W steps of each test file). Re-runs reproduce the stored runs exactly, except the BATADAL graph models, which run on the CPU and are not bit-reproducible there (both values are shown).

| Dataset   | Comparison (AUC-PR)                        |   Δ (tables) |   Δ (re-run) |   Δ (re-run, common grid) | 95% bootstrap CI   |   bootstrap p |   t-test p (seeds) |
|:----------|:-------------------------------------------|-------------:|-------------:|--------------------------:|:-------------------|--------------:|-------------------:|
| HAI 21.03 | GRU: cost of privacy (FedAvg − FedPG)      |        0.14  |        0.14  |                     0.14  | [+0.099, +0.190]   |        0.0005 |             0.0065 |
| HAI 21.03 | GRU: gain from federation (FedAvg − local) |        0.199 |        0.199 |                     0.199 | [+0.148, +0.255]   |        0.0005 |             0.0047 |
| HAI 21.03 | GRU: FedPG − local                         |        0.059 |        0.059 |                     0.059 | [+0.040, +0.079]   |        0.0005 |             0.0316 |
| HAI 21.03 | ST-GNN: cost of privacy                    |        0.018 |        0.018 |                     0.018 | [+0.006, +0.030]   |        0.009  |             0.0836 |
| HAI 21.03 | Hybrid: cost of privacy                    |        0.031 |        0.031 |                     0.031 | [+0.012, +0.053]   |        0.003  |             0.0364 |
| HAI 21.03 | Hybrid: gain from federation               |        0.022 |        0.022 |                     0.022 | [+0.007, +0.037]   |        0.007  |             0.0309 |
| HAI 21.03 | Hybrid: FedPG − local                      |       -0.009 |       -0.009 |                    -0.009 | [-0.027, +0.007]   |        0.274  |             0.4238 |
| HAI 21.03 | GDN (default): cost of privacy             |        0.173 |        0.173 |                     0.173 | [+0.122, +0.224]   |        0.0005 |             0.0075 |
| HAI 21.03 | Private: ST-GNN FedPG − GRU FedPG          |       -0.003 |       -0.003 |                    -0.003 | [-0.061, +0.041]   |        0.792  |             0.7463 |
| HAI 21.03 | Private: Hybrid FedPG − GRU FedPG          |        0.032 |        0.032 |                     0.032 | [-0.021, +0.069]   |        0.267  |             0.1633 |
| HAI 21.03 | Private: Hybrid local − GRU FedPG          |        0.041 |        0.041 |                     0.041 | [-0.007, +0.076]   |        0.103  |             0.0227 |
| HAI 21.03 | Shared GRU − private ST-GNN                |        0.143 |        0.143 |                     0.143 | [+0.080, +0.225]   |        0.0005 |             0.0089 |
| HAI 21.03 | Shared GRU − private Hybrid                |        0.108 |        0.108 |                     0.108 | [+0.053, +0.186]   |        0.0005 |             0.0215 |
| HAI 21.03 | Shared MLP − private ST-GNN                |        0.01  |        0.01  |                     0.01  | [-0.067, +0.103]   |        0.699  |             0.0412 |
| HAI 23.05 | GRU: cost of privacy (FedAvg − FedPG)      |        0.096 |        0.096 |                     0.096 | [+0.030, +0.143]   |        0.0005 |             0.002  |
| HAI 23.05 | GRU: gain from federation (FedAvg − local) |        0.103 |        0.103 |                     0.103 | [+0.030, +0.156]   |        0.0005 |             0.0005 |
| HAI 23.05 | GRU: FedPG − local                         |        0.007 |        0.007 |                     0.007 | [-0.003, +0.021]   |        0.317  |             0.084  |
| HAI 23.05 | ST-GNN: cost of privacy                    |        0.002 |        0.002 |                     0.002 | [-0.016, +0.019]   |        0.746  |             0.7107 |
| HAI 23.05 | Hybrid: cost of privacy                    |       -0.001 |       -0.001 |                    -0.001 | [-0.028, +0.025]   |        0.96   |             0.8425 |
| HAI 23.05 | Hybrid: gain from federation               |       -0.028 |       -0.028 |                    -0.028 | [-0.066, -0.002]   |        0.013  |             0.0232 |
| HAI 23.05 | Hybrid: FedPG − local                      |       -0.027 |       -0.027 |                    -0.027 | [-0.061, -0.003]   |        0.011  |             0.0269 |
| HAI 23.05 | GDN (default): cost of privacy             |        0.066 |        0.066 |                     0.066 | [+0.002, +0.138]   |        0.028  |             0.0831 |
| HAI 23.05 | Private: ST-GNN FedPG − GRU FedPG          |       -0.017 |       -0.017 |                    -0.017 | [-0.090, +0.054]   |        0.793  |             0.1444 |
| HAI 23.05 | Private: Hybrid FedPG − GRU FedPG          |        0.006 |        0.006 |                     0.006 | [-0.054, +0.061]   |        0.798  |             0.6709 |
| HAI 23.05 | Private: Hybrid local − GRU FedPG          |        0.033 |        0.033 |                     0.033 | [-0.011, +0.071]   |        0.123  |             0.0588 |
| HAI 23.05 | Shared GRU − private ST-GNN                |        0.113 |        0.113 |                     0.113 | [-0.009, +0.213]   |        0.093  |             0.0031 |
| HAI 23.05 | Shared GRU − private Hybrid                |        0.09  |        0.09  |                     0.09  | [-0.015, +0.177]   |        0.13   |             0.0132 |
| HAI 23.05 | Shared MLP − private ST-GNN                |        0.148 |        0.148 |                     0.148 | [+0.015, +0.247]   |        0.016  |             0.0009 |
| BATADAL   | GRU: cost of privacy (FedAvg − FedPG)      |        0.004 |        0.004 |                     0.004 | [-0.032, +0.041]   |        0.792  |             0.5985 |
| BATADAL   | GRU: gain from federation (FedAvg − local) |        0.055 |        0.055 |                     0.055 | [+0.023, +0.095]   |        0.0005 |             0.0199 |
| BATADAL   | GRU: FedPG − local                         |        0.051 |        0.051 |                     0.051 | [+0.019, +0.089]   |        0.001  |             0.0332 |
| BATADAL   | ST-GNN: cost of privacy                    |        0.016 |        0.019 |                     0.019 | [-0.014, +0.063]   |        0.292  |             0.1716 |
| BATADAL   | Hybrid: cost of privacy                    |        0.012 |        0.01  |                     0.01  | [-0.033, +0.049]   |        0.644  |             0.1917 |
| BATADAL   | Hybrid: gain from federation               |        0.1   |        0.102 |                     0.102 | [+0.044, +0.169]   |        0.0005 |             0.0103 |
| BATADAL   | Hybrid: FedPG − local                      |        0.088 |        0.092 |                     0.092 | [+0.050, +0.143]   |        0.0005 |             0.0055 |
| BATADAL   | GDN (default): cost of privacy             |       -0.003 |       -0.001 |                    -0.001 | [-0.040, +0.040]   |        0.871  |             0.8504 |
| BATADAL   | Private: ST-GNN FedPG − GRU FedPG          |       -0.203 |       -0.208 |                    -0.208 | [-0.325, -0.097]   |        0.0005 |             0.0045 |
| BATADAL   | Private: Hybrid FedPG − GRU FedPG          |       -0.051 |       -0.052 |                    -0.052 | [-0.144, +0.030]   |        0.238  |             0.0213 |
| BATADAL   | Private: Hybrid local − GRU FedPG          |       -0.14  |       -0.144 |                    -0.144 | [-0.243, -0.051]   |        0.0005 |             0      |
| BATADAL   | Shared GRU − private ST-GNN                |        0.207 |        0.212 |                     0.212 | [+0.107, +0.320]   |        0.0005 |             0.0068 |
| BATADAL   | Shared GRU − private Hybrid                |        0.055 |        0.056 |                     0.056 | [-0.012, +0.133]   |        0.117  |             0.0525 |
| BATADAL   | Shared MLP − private ST-GNN                |        0.143 |        0.148 |                     0.148 | [+0.075, +0.233]   |        0.0005 |             0.0157 |

Per configuration:

| Dataset   | Configuration   |   AUC-PR (tables) |   AUC-PR (re-run) |   AUC-PR (common grid) | 95% bootstrap CI   |
|:----------|:----------------|------------------:|------------------:|-----------------------:|:-------------------|
| HAI 21.03 | gdn_fedavg      |             0.427 |             0.427 |                  0.427 | [0.312, 0.547]     |
| HAI 21.03 | gdn_fedpg       |             0.255 |             0.255 |                  0.255 | [0.162, 0.366]     |
| HAI 21.03 | gru_fedavg      |             0.547 |             0.547 |                  0.547 | [0.427, 0.671]     |
| HAI 21.03 | gru_fedpg_full  |             0.407 |             0.407 |                  0.407 | [0.301, 0.524]     |
| HAI 21.03 | gru_local       |             0.348 |             0.348 |                  0.348 | [0.242, 0.465]     |
| HAI 21.03 | hybrid_fedavg   |             0.47  |             0.47  |                  0.47  | [0.349, 0.584]     |
| HAI 21.03 | hybrid_fedpg    |             0.439 |             0.439 |                  0.439 | [0.324, 0.556]     |
| HAI 21.03 | hybrid_local    |             0.448 |             0.448 |                  0.448 | [0.331, 0.561]     |
| HAI 21.03 | mlp_fedavg      |             0.414 |             0.414 |                  0.414 | [0.292, 0.549]     |
| HAI 21.03 | stgnn_fedavg    |             0.422 |             0.422 |                  0.422 | [0.308, 0.536]     |
| HAI 21.03 | stgnn_fedpg     |             0.404 |             0.404 |                  0.404 | [0.295, 0.513]     |
| HAI 23.05 | gdn_fedavg      |             0.239 |             0.239 |                  0.239 | [0.060, 0.467]     |
| HAI 23.05 | gdn_fedpg       |             0.173 |             0.173 |                  0.173 | [0.050, 0.348]     |
| HAI 23.05 | gru_fedavg      |             0.318 |             0.318 |                  0.318 | [0.094, 0.567]     |
| HAI 23.05 | gru_fedpg_full  |             0.222 |             0.222 |                  0.222 | [0.058, 0.442]     |
| HAI 23.05 | gru_local       |             0.215 |             0.215 |                  0.215 | [0.058, 0.428]     |
| HAI 23.05 | hybrid_fedavg   |             0.227 |             0.227 |                  0.227 | [0.081, 0.410]     |
| HAI 23.05 | hybrid_fedpg    |             0.228 |             0.228 |                  0.228 | [0.081, 0.412]     |
| HAI 23.05 | hybrid_local    |             0.255 |             0.255 |                  0.255 | [0.086, 0.463]     |
| HAI 23.05 | mlp_fedavg      |             0.354 |             0.354 |                  0.354 | [0.117, 0.597]     |
| HAI 23.05 | stgnn_fedavg    |             0.207 |             0.207 |                  0.207 | [0.077, 0.375]     |
| HAI 23.05 | stgnn_fedpg     |             0.205 |             0.205 |                  0.205 | [0.077, 0.372]     |
| BATADAL   | gdn_fedavg      |             0.521 |             0.52  |                  0.52  | [0.351, 0.684]     |
| BATADAL   | gdn_fedpg       |             0.524 |             0.522 |                  0.522 | [0.358, 0.681]     |
| BATADAL   | gru_fedavg      |             0.704 |             0.704 |                  0.704 | [0.558, 0.827]     |
| BATADAL   | gru_fedpg_full  |             0.7   |             0.7   |                  0.7   | [0.558, 0.823]     |
| BATADAL   | gru_local       |             0.649 |             0.649 |                  0.649 | [0.494, 0.784]     |
| BATADAL   | hybrid_fedavg   |             0.661 |             0.658 |                  0.658 | [0.498, 0.794]     |
| BATADAL   | hybrid_fedpg    |             0.649 |             0.648 |                  0.648 | [0.490, 0.783]     |
| BATADAL   | hybrid_local    |             0.56  |             0.556 |                  0.556 | [0.381, 0.714]     |
| BATADAL   | mlp_fedavg      |             0.64  |             0.64  |                  0.64  | [0.471, 0.784]     |
| BATADAL   | stgnn_fedavg    |             0.514 |             0.512 |                  0.512 | [0.326, 0.679]     |
| BATADAL   | stgnn_fedpg     |             0.497 |             0.492 |                  0.492 | [0.309, 0.664]     |