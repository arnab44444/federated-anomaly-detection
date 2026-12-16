Reference-only metrics (oracle threshold / point adjustment inflate scores; not used for claims).

| Method                                       |   seeds | best-F1 (oracle)   | PA-F1         |
|:---------------------------------------------|--------:|:-------------------|:--------------|
| Z-score (no model)                           |       3 | 0.191 ± 0.000      | 0.180 ± 0.000 |
| Persistence (no model)                       |       3 | 0.200 ± 0.000      | 0.730 ± 0.000 |
| Isolation Forest (central)                   |       3 | 0.198 ± 0.031      | 0.384 ± 0.061 |
| MLP-forecaster + FedAvg                      |       3 | 0.486 ± 0.002      | 0.781 ± 0.019 |
| GRU-forecaster + FedAvg                      |       3 | 0.611 ± 0.008      | 0.820 ± 0.017 |
| GRU + FedPG (private output layer)           |       3 | 0.449 ± 0.003      | 0.322 ± 0.014 |
| GRU + FedPG (private input & output weights) |       3 | 0.487 ± 0.006      | 0.371 ± 0.051 |
| GRU local-only                               |       3 | 0.461 ± 0.010      | 0.267 ± 0.048 |
| USAD + FedAvg                                |       3 | 0.204 ± 0.006      | 0.170 ± 0.037 |
| GDN + FedAvg                                 |       3 | 0.514 ± 0.008      | 0.678 ± 0.027 |
| GDN + FedPG (private graph)                  |       3 | 0.349 ± 0.022      | 0.292 ± 0.058 |
| ST-GNN + FedAvg                              |       3 | 0.489 ± 0.016      | 0.759 ± 0.019 |
| ST-GNN + FedProx                             |       3 | 0.426 ± 0.015      | 0.739 ± 0.034 |
| ST-GNN + FedPG (private graph)               |       3 | 0.475 ± 0.017      | 0.748 ± 0.025 |
| ST-GNN local-only                            |       3 | 0.486 ± 0.021      | 0.717 ± 0.031 |
| GRU-PG model + FedAvg                        |       3 | 0.350 ± 0.012      | 0.799 ± 0.000 |
| GRU-PG + FedPG (private sensor maps)         |       3 | 0.308 ± 0.008      | 0.806 ± 0.008 |
| GRU-PG model local-only                      |       3 | 0.331 ± 0.005      | 0.760 ± 0.002 |
| GRU-PG model centralised (ref.)              |       3 | 0.426 ± 0.027      | 0.820 ± 0.003 |
| USAD centralised (ref.)                      |       3 | 0.615 ± 0.017      | 0.756 ± 0.047 |
| GRU centralised (ref.)                       |       3 | 0.660 ± 0.018      | 0.871 ± 0.017 |
| GDN centralised (ref.)                       |       3 | 0.429 ± 0.042      | 0.584 ± 0.072 |
| ST-GNN centralised (ref.)                    |       3 | 0.499 ± 0.015      | 0.776 ± 0.005 |