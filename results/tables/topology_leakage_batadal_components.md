Leakage per uploaded sensor-indexed block (std over seed × client).

| Model / protocol                   | Uploaded block used by the server              | loop-AUC      |   n (seed × client) |
|:-----------------------------------|:-----------------------------------------------|:--------------|--------------------:|
| ST-GNN + FedAvg                    | node_emb                                       | 0.544 ± 0.014 |                  12 |
| GRU-PG model + FedAvg              | node_in (input map)                            | 0.594 ± 0.024 |                  12 |
| GRU-PG model + FedAvg              | node_out (output map)                          | 0.671 ± 0.019 |                  12 |
| GRU-forecaster + FedAvg            | gru.weight_ih_l0 (input weights)               | 0.621 ± 0.035 |                  12 |
| GRU-forecaster + FedAvg            | head (output layer)                            | 0.746 ± 0.028 |                  12 |
| GRU + FedPG (private output layer) | gru.weight_ih_l0 (input weights; head private) | 0.627 ± 0.037 |                  12 |
| MLP-forecaster + FedAvg            | net.1 (input layer, all time steps)            | 0.645 ± 0.019 |                  12 |
| MLP-forecaster + FedAvg            | net.6 (output layer)                           | 0.669 ± 0.024 |                  12 |