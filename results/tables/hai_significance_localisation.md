Per-event localisation comparison.

| vs                                           |   AC@1 ST-GNN FedPG |   AC@1 other |   Wilcoxon p (50 events) |
|:---------------------------------------------|--------------------:|-------------:|-------------------------:|
| GDN centralised (ref.)                       |               0.973 |        0.9   |                 0.00131  |
| GDN + FedAvg                                 |               0.973 |        0.843 |                 4.57e-06 |
| GDN + FedPG (private graph)                  |               0.973 |        0.829 |                 8.83e-06 |
| GRU centralised (ref.)                       |               0.973 |        0.966 |                 0.284    |
| GRU-forecaster + FedAvg                      |               0.973 |        0.96  |                 0.573    |
| GRU + FedPG (private input & output weights) |               0.973 |        0.886 |                 0.00573  |
| GRU + FedPG (private output layer)           |               0.973 |        0.867 |                 2.73e-05 |
| GRU local-only                               |               0.973 |        0.882 |                 0.00266  |
| GRU-PG model centralised (ref.)              |               0.973 |        0.906 |                 0.0044   |
| GRU-PG model + FedAvg                        |               0.973 |        0.941 |                 0.0348   |
| GRU-PG + FedPG (private sensor maps)         |               0.973 |        0.913 |                 0.0143   |
| GRU-PG model local-only                      |               0.973 |        0.921 |                 0.000927 |
| MLP-forecaster + FedAvg                      |               0.973 |        0.92  |                 0.038    |
| Persistence (no model)                       |               0.973 |        0.833 |                 0.00951  |
| ST-GNN centralised (ref.)                    |               0.973 |        0.961 |                 0.172    |
| ST-GNN + FedAvg                              |               0.973 |        0.978 |                 0.357    |
| ST-GNN + FedProx                             |               0.973 |        0.967 |                 0.786    |
| ST-GNN local-only                            |               0.973 |        0.967 |                 0.269    |
| USAD centralised (ref.)                      |               0.973 |        0.894 |                 0.00131  |
| USAD + FedAvg                                |               0.973 |        0.694 |                 2.64e-07 |
| Z-score (no model)                           |               0.973 |        0.61  |                 1.77e-07 |