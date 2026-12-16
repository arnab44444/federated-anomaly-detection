Leakage per uploaded sensor-indexed block (std over seed × client).

| Model / protocol                   | Uploaded block used by the server              | loop-AUC      |   n (seed × client) |
|:-----------------------------------|:-----------------------------------------------|:--------------|--------------------:|
| ST-GNN + FedAvg                    | node_emb                                       | 0.614 ± 0.063 |                  24 |
| GRU-PG model + FedAvg              | node_in (input map)                            | 0.579 ± 0.019 |                  24 |
| GRU-PG model + FedAvg              | node_out (output map)                          | 0.634 ± 0.039 |                  24 |
| GRU-forecaster + FedAvg            | gru.weight_ih_l0 (input weights)               | 0.585 ± 0.030 |                  24 |
| GRU-forecaster + FedAvg            | head (output layer)                            | 0.762 ± 0.013 |                  24 |
| GRU + FedPG (private output layer) | gru.weight_ih_l0 (input weights; head private) | 0.593 ± 0.025 |                  24 |
| MLP-forecaster + FedAvg            | net.1 (input layer, all time steps)            | 0.717 ± 0.022 |                  24 |
| MLP-forecaster + FedAvg            | net.6 (output layer)                           | 0.664 ± 0.021 |                  24 |