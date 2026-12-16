Leakage per uploaded sensor-indexed block (FedAvg; std over seed × client). A server can pick the most informative block, so the maximum per model is the relevant leakage.

| Model / protocol                   | Uploaded block used by the server              | loop-AUC      |   n (seed × client) |
|:-----------------------------------|:-----------------------------------------------|:--------------|--------------------:|
| ST-GNN + FedAvg                    | node_emb                                       | 0.573 ± 0.008 |                  18 |
| GRU-PG model + FedAvg              | node_in (input map)                            | 0.537 ± 0.040 |                  18 |
| GRU-PG model + FedAvg              | node_out (output map)                          | 0.552 ± 0.028 |                  18 |
| GRU-forecaster + FedAvg            | gru.weight_ih_l0 (input weights)               | 0.557 ± 0.055 |                  18 |
| GRU-forecaster + FedAvg            | head (output layer)                            | 0.748 ± 0.009 |                  18 |
| GRU + FedPG (private output layer) | gru.weight_ih_l0 (input weights; head private) | 0.540 ± 0.041 |                  18 |
| MLP-forecaster + FedAvg            | net.1 (input layer, all time steps)            | 0.670 ± 0.041 |                  18 |
| MLP-forecaster + FedAvg            | net.6 (output layer)                           | 0.704 ± 0.032 |                  18 |