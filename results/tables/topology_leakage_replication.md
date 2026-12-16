Server-side topology leakage on both datasets (mean over seeds of the per-client loop-AUC).

| Model / protocol                             | Server loop-AUC 21.03   | Server loop-AUC 23.05   |   Raw-data loop-AUC 21.03 |   Raw-data loop-AUC 23.05 |
|:---------------------------------------------|:------------------------|:------------------------|--------------------------:|--------------------------:|
| ST-GNN + FedAvg                              | 0.573                   | 0.614                   |                     0.671 |                     0.701 |
| ST-GNN + FedPG (private graph)               | n/a                     | n/a                     |                     0.671 |                     0.701 |
| GRU-PG model + FedAvg                        | 0.542                   | 0.580                   |                     0.671 |                     0.701 |
| GRU-PG + FedPG (private sensor maps)         | n/a                     | n/a                     |                     0.671 |                     0.701 |
| GRU-forecaster + FedAvg                      | 0.674                   | 0.696                   |                     0.671 |                     0.701 |
| GRU + FedPG (private output layer)           | 0.540                   | 0.593                   |                     0.671 |                     0.701 |
| GRU + FedPG (private input & output weights) | n/a                     | n/a                     |                     0.671 |                     0.701 |
| MLP-forecaster + FedAvg                      | 0.672                   | 0.720                   |                     0.671 |                     0.701 |