Server loop-AUC (per-client uploads, mean over seeds) on all three datasets.

| Model / protocol                             | 21.03   | 23.05   | BATADAL   |
|:---------------------------------------------|:--------|:--------|:----------|
| ST-GNN + FedAvg                              | 0.573   | 0.614   | 0.544     |
| ST-GNN + FedPG (private graph)               | n/a     | n/a     | n/a       |
| GRU-PG model + FedAvg                        | 0.542   | 0.580   | 0.657     |
| GRU-PG + FedPG (private sensor maps)         | n/a     | n/a     | n/a       |
| GRU-forecaster + FedAvg                      | 0.674   | 0.696   | 0.647     |
| GRU + FedPG (private output layer)           | 0.540   | 0.593   | 0.627     |
| GRU + FedPG (private input & output weights) | n/a     | n/a     | n/a       |
| MLP-forecaster + FedAvg                      | 0.672   | 0.720   | 0.651     |
| Raw site data |corr| (reference)             | 0.671   | 0.701   | 0.582     |
| Name-only attacker                           | 0.500   | 0.500   | 0.686     |