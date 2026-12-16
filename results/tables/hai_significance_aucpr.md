Paired tests on AUC-PR.

| vs                                           |   Δ (ST-GNN FedPG − other) |   paired t-test p (seeds) |   Wilcoxon p (seed×client, indicative) |   n seeds |
|:---------------------------------------------|---------------------------:|--------------------------:|---------------------------------------:|----------:|
| GDN centralised (ref.)                       |                     0.0472 |                  0.254    |                               0.00769  |         3 |
| GDN + FedAvg                                 |                    -0.0207 |                  0.0682   |                               0.212    |         3 |
| GDN + FedPG (private graph)                  |                     0.152  |                  0.018    |                               7.63e-06 |         3 |
| GRU centralised (ref.)                       |                    -0.2069 |                  0.00845  |                               7.63e-06 |         3 |
| GRU-forecaster + FedAvg                      |                    -0.1404 |                  0.000459 |                               7.63e-06 |         3 |
| GRU + FedPG (private input & output weights) |                     0.0315 |                  0.0902   |                               0.551    |         3 |
| GRU + FedPG (private output layer)           |                     0.0754 |                  0.0149   |                               0.0104   |         3 |
| GRU local-only                               |                     0.062  |                  0.00969  |                               0.0237   |         3 |
| GRU-PG model centralised (ref.)              |                     0.028  |                  0.33     |                               0.0304   |         3 |
| GRU-PG model + FedAvg                        |                     0.1029 |                  0.00309  |                               7.63e-06 |         3 |
| GRU-PG + FedPG (private sensor maps)         |                     0.1336 |                  0.00311  |                               7.63e-06 |         3 |
| GRU-PG model local-only                      |                     0.1237 |                  0.00408  |                               7.63e-06 |         3 |
| Isolation Forest (central)                   |                     0.2988 |                  0.000915 |                               7.63e-06 |         3 |
| MLP-forecaster + FedAvg                      |                    -0.0078 |                  0.534    |                               0.265    |         3 |
| Persistence (no model)                       |                     0.2621 |                  0.00152  |                               7.63e-06 |         3 |
| ST-GNN centralised (ref.)                    |                    -0.0329 |                  0.00454  |                               2.29e-05 |         3 |
| ST-GNN + FedAvg                              |                    -0.0138 |                  0.0189   |                               0.0342   |         3 |
| ST-GNN + FedProx                             |                     0.0592 |                  0.0108   |                               2.29e-05 |         3 |
| ST-GNN local-only                            |                    -0.0073 |                  0.54     |                               0.766    |         3 |
| USAD centralised (ref.)                      |                    -0.0995 |                  0.00351  |                               1.53e-05 |         3 |
| USAD + FedAvg                                |                     0.2801 |                  0.00258  |                               7.63e-06 |         3 |
| Z-score (no model)                           |                     0.2946 |                  0.0012   |                               7.63e-06 |         3 |