Paired comparison of the tuned hybrid FedPG model.

| Hybrid FedPG vs                              | metric       |       Δ |   paired t-test p (seeds) |   n |
|:---------------------------------------------|:-------------|--------:|--------------------------:|----:|
| GRU + FedAvg                                 | main.auc_pr  | -0.1078 |                  0.0215   |   3 |
| GRU + FedAvg                                 | main.auc_roc | -0.0408 |                  0.0132   |   3 |
| ST-GNN + FedPG                               | main.auc_pr  |  0.0353 |                  0.0397   |   3 |
| ST-GNN + FedPG                               | main.auc_roc | -0.0022 |                  0.81     |   3 |
| Hybrid ST-GNN-GRU + FedAvg                   | main.auc_pr  | -0.031  |                  0.0365   |   3 |
| Hybrid ST-GNN-GRU + FedAvg                   | main.auc_roc | -0.0256 |                  0.0393   |   3 |
| Hybrid ST-GNN-GRU local-only                 | main.auc_pr  | -0.0089 |                  0.426    |   3 |
| Hybrid ST-GNN-GRU local-only                 | main.auc_roc | -0.0084 |                  0.241    |   3 |
| GDN + FedAvg                                 | main.auc_pr  |  0.155  |                  0.0331   |   3 |
| GDN + FedAvg                                 | main.auc_roc |  0.0849 |                  0.0259   |   3 |
| GRU + FedPG (private input & output weights) | main.auc_pr  |  0.0325 |                  0.162    |   3 |
| GRU + FedPG (private input & output weights) | main.auc_roc |  0.0519 |                  0.0317   |   3 |
| GRU local-only                               | main.auc_pr  |  0.0911 |                  0.0022   |   3 |
| GRU local-only                               | main.auc_roc |  0.0911 |                  0.000106 |   3 |