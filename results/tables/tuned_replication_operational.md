Topology-private comparisons on false alarms, event recall and AUC-ROC (paired t-test over 3 seeds, * p < 0.05). For false alarms a negative Δ favours the first model.

| Metric                 | Comparison (tuned)                 | HAI 21.03                               | HAI 23.05                               |
|:-----------------------|:-----------------------------------|:----------------------------------------|:----------------------------------------|
| false-alarm episodes/h | ST-GNN FedPG vs GRU FedPG (in+out) | 0.539 vs 1.168 (Δ -0.629, p=0.132)      | 0.589 vs 2.455 (Δ -1.867, p=0.0255) *   |
| false-alarm episodes/h | Hybrid FedPG vs GRU FedPG (in+out) | 1.761 vs 1.168 (Δ +0.593, p=0.426)      | 0.570 vs 2.455 (Δ -1.885, p=0.0226) *   |
| false-alarm episodes/h | Hybrid local vs GRU FedPG (in+out) | 1.749 vs 1.168 (Δ +0.581, p=0.362)      | 0.579 vs 2.455 (Δ -1.876, p=0.0189) *   |
| false-alarm episodes/h | ST-GNN FedPG vs GRU local          | 0.539 vs 6.073 (Δ -5.534, p=0.184)      | 0.589 vs 1.809 (Δ -1.220, p=0.119)      |
| false-alarm episodes/h | Hybrid FedPG vs GRU local          | 1.761 vs 6.073 (Δ -4.313, p=0.262)      | 0.570 vs 1.809 (Δ -1.239, p=0.112)      |
| event recall           | ST-GNN FedPG vs GRU FedPG (in+out) | 0.618 vs 0.850 (Δ -0.232, p=0.00235) *  | 0.349 vs 0.597 (Δ -0.248, p=0.000385) * |
| event recall           | Hybrid FedPG vs GRU FedPG (in+out) | 0.679 vs 0.850 (Δ -0.171, p=0.00407) *  | 0.390 vs 0.597 (Δ -0.207, p=0.000315) * |
| event recall           | Hybrid local vs GRU FedPG (in+out) | 0.651 vs 0.850 (Δ -0.199, p=0.0032) *   | 0.400 vs 0.597 (Δ -0.197, p=0.00242) *  |
| event recall           | ST-GNN FedPG vs GRU local          | 0.618 vs 0.913 (Δ -0.296, p=0.00187) *  | 0.349 vs 0.615 (Δ -0.266, p=0.00207) *  |
| event recall           | Hybrid FedPG vs GRU local          | 0.679 vs 0.913 (Δ -0.234, p=0.00331) *  | 0.390 vs 0.615 (Δ -0.224, p=0.00442) *  |
| AUC-ROC                | ST-GNN FedPG vs GRU FedPG (in+out) | 0.838 vs 0.784 (Δ +0.054, p=0.00431) *  | 0.672 vs 0.647 (Δ +0.025, p=0.0736)     |
| AUC-ROC                | Hybrid FedPG vs GRU FedPG (in+out) | 0.836 vs 0.784 (Δ +0.052, p=0.0317) *   | 0.673 vs 0.647 (Δ +0.026, p=0.0718)     |
| AUC-ROC                | Hybrid local vs GRU FedPG (in+out) | 0.844 vs 0.784 (Δ +0.060, p=0.00643) *  | 0.675 vs 0.647 (Δ +0.028, p=0.042) *    |
| AUC-ROC                | ST-GNN FedPG vs GRU local          | 0.838 vs 0.745 (Δ +0.093, p=0.00899) *  | 0.672 vs 0.647 (Δ +0.025, p=0.0472) *   |
| AUC-ROC                | Hybrid FedPG vs GRU local          | 0.836 vs 0.745 (Δ +0.091, p=0.000106) * | 0.673 vs 0.647 (Δ +0.026, p=0.0441) *   |