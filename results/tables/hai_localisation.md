Process-level root-cause localisation on the 50 HAI 21.03 test attacks.

| Method                                       | AC@1          | AC@2          | AC@1 raw-error scoring   |
|:---------------------------------------------|:--------------|:--------------|:-------------------------|
| GDN centralised (ref.)                       | 0.900 ± 0.037 | 0.980 ± 0.009 | 0.880 ± 0.028            |
| GDN + FedAvg                                 | 0.843 ± 0.034 | 0.977 ± 0.000 | 0.873 ± 0.057            |
| GDN + FedPG (private graph)                  | 0.829 ± 0.037 | 0.969 ± 0.011 | 0.868 ± 0.061            |
| GRU centralised (ref.)                       | 0.966 ± 0.006 | 1.000 ± 0.000 | 0.913 ± 0.009            |
| GRU-forecaster + FedAvg                      | 0.960 ± 0.007 | 1.000 ± 0.000 | 0.980 ± 0.000            |
| GRU + FedPG (private input & output weights) | 0.886 ± 0.003 | 0.993 ± 0.003 | 0.932 ± 0.002            |
| GRU + FedPG (private output layer)           | 0.867 ± 0.019 | 0.992 ± 0.003 | 0.936 ± 0.002            |
| GRU local-only                               | 0.882 ± 0.003 | 0.991 ± 0.004 | 0.937 ± 0.000            |
| GRU-PG model centralised (ref.)              | 0.906 ± 0.037 | 0.977 ± 0.003 | 0.620 ± 0.033            |
| GRU-PG model + FedAvg                        | 0.941 ± 0.007 | 0.988 ± 0.009 | 0.580 ± 0.016            |
| GRU-PG + FedPG (private sensor maps)         | 0.913 ± 0.015 | 0.979 ± 0.003 | 0.574 ± 0.011            |
| GRU-PG model local-only                      | 0.921 ± 0.022 | 0.979 ± 0.003 | 0.561 ± 0.012            |
| MLP-forecaster + FedAvg                      | 0.920 ± 0.014 | 0.966 ± 0.006 | 0.967 ± 0.009            |
| Persistence (no model)                       | 0.833 ± 0.000 | 0.960 ± 0.000 | 0.500 ± 0.000            |
| ST-GNN centralised (ref.)                    | 0.961 ± 0.009 | 0.987 ± 0.009 | 0.673 ± 0.041            |
| ST-GNN + FedAvg                              | 0.978 ± 0.002 | 0.982 ± 0.002 | 0.680 ± 0.028            |
| ST-GNN + FedPG (private graph)               | 0.973 ± 0.003 | 0.987 ± 0.005 | 0.681 ± 0.058            |
| ST-GNN + FedProx                             | 0.967 ± 0.005 | 0.980 ± 0.000 | 0.700 ± 0.016            |
| ST-GNN local-only                            | 0.967 ± 0.008 | 0.981 ± 0.003 | 0.696 ± 0.009            |
| USAD centralised (ref.)                      | 0.894 ± 0.025 | 0.996 ± 0.002 | 0.973 ± 0.009            |
| USAD + FedAvg                                | 0.694 ± 0.019 | 0.937 ± 0.007 | 0.920 ± 0.000            |
| Z-score (no model)                           | 0.610 ± 0.000 | 0.930 ± 0.000 | 0.920 ± 0.000            |
| Random ranking (expected)                    | 0.320         | –             | –                        |
| Always most-attacked process (P1)            | 0.680         | –             | –                        |