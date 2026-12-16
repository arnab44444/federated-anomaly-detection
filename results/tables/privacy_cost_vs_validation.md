Validation MSE (best round, mean over seeds; default configurations) vs detection AUC-PR under FedAvg and FedPG (all sensor-indexed parameters private). The validation loss, which a site can measure without attack labels, does not predict the detection cost of privacy.

| Dataset   | Model   |   Val. MSE FedAvg |   Val. MSE FedPG | Val. MSE change   |   AUC-PR FedAvg |   AUC-PR FedPG |   AUC-PR change |
|:----------|:--------|------------------:|-----------------:|:------------------|----------------:|---------------:|----------------:|
| HAI 21.03 | GRU     |            0.0924 |           0.1339 | +44.8%            |           0.547 |          0.375 |          -0.172 |
| HAI 21.03 | ST-GNN  |            0.0857 |           0.0861 | +0.4%             |           0.421 |          0.407 |          -0.014 |
| HAI 23.05 | GRU     |            0.0777 |           0.0799 | +2.8%             |           0.318 |          0.211 |          -0.107 |
| HAI 23.05 | ST-GNN  |            0.0559 |           0.0572 | +2.3%             |           0.214 |          0.222 |           0.008 |
| BATADAL   | GRU     |            0.1094 |           0.1755 | +60.5%            |           0.704 |          0.698 |          -0.006 |
| BATADAL   | ST-GNN  |            0.2806 |           0.2926 | +4.3%             |           0.487 |          0.5   |           0.012 |