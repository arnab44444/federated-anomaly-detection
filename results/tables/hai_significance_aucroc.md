Paired tests on AUC-ROC.

| vs                                           |   Δ (ST-GNN FedPG − other) |   paired t-test p (seeds) |   Wilcoxon p (seed×client, indicative) |   n seeds |
|:---------------------------------------------|---------------------------:|--------------------------:|---------------------------------------:|----------:|
| GDN centralised (ref.)                       |                     0.0375 |                  0.0444   |                               1.53e-05 |         3 |
| GDN + FedAvg                                 |                     0.0474 |                  0.0456   |                               1.53e-05 |         3 |
| GDN + FedPG (private graph)                  |                     0.1504 |                  0.00525  |                               7.63e-06 |         3 |
| GRU centralised (ref.)                       |                    -0.0771 |                  0.000748 |                               7.63e-06 |         3 |
| GRU-forecaster + FedAvg                      |                    -0.0299 |                  0.000691 |                               7.63e-06 |         3 |
| GRU + FedPG (private input & output weights) |                     0.0878 |                  0.00046  |                               0.000145 |         3 |
| GRU + FedPG (private output layer)           |                     0.1238 |                  0.00113  |                               0.000107 |         3 |
| GRU local-only                               |                     0.1009 |                  0.00119  |                               3.81e-05 |         3 |
| GRU-PG model centralised (ref.)              |                    -0.0137 |                  0.0605   |                               5.34e-05 |         3 |
| GRU-PG model + FedAvg                        |                     0.0155 |                  0.0112   |                               0.000107 |         3 |
| GRU-PG + FedPG (private sensor maps)         |                     0.0218 |                  0.018    |                               7.63e-06 |         3 |
| GRU-PG model local-only                      |                     0.0237 |                  0.01     |                               0.000107 |         3 |
| Isolation Forest (central)                   |                     0.0883 |                  0.0029   |                               7.63e-06 |         3 |
| MLP-forecaster + FedAvg                      |                    -0.0025 |                  0.0791   |                               0.325    |         3 |
| Persistence (no model)                       |                     0.1143 |                  0.000201 |                               7.63e-06 |         3 |
| ST-GNN centralised (ref.)                    |                    -0.0117 |                  0.0265   |                               7.63e-06 |         3 |
| ST-GNN + FedAvg                              |                    -0.0011 |                  0.659    |                               0.58     |         3 |
| ST-GNN + FedProx                             |                     0.0278 |                  0.0106   |                               1.53e-05 |         3 |
| ST-GNN local-only                            |                    -0.0014 |                  0.809    |                               0.865    |         3 |
| USAD centralised (ref.)                      |                    -0.0125 |                  0.0448   |                               0.0304   |         3 |
| USAD + FedAvg                                |                     0.2641 |                  0.000815 |                               7.63e-06 |         3 |
| Z-score (no model)                           |                     0.2674 |                  3.68e-05 |                               7.63e-06 |         3 |