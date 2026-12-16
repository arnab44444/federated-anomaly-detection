Ablations of ST-GNN + FedPG (mean ± std over seeds).

| Variant                                          |   seeds | AUC-ROC       | AUC-PR        | Event recall   | AC@1          |
|:-------------------------------------------------|--------:|:--------------|:--------------|:---------------|:--------------|
| FedPG ST-GNN (full)                              |       3 | 0.847 ± 0.002 | 0.407 ± 0.014 | 0.622 ± 0.028  | 0.973 ± 0.003 |
| − score smoothing (k=1)                          |       3 | 0.838 ± 0.003 | 0.275 ± 0.018 | 0.596 ± 0.030  | 0.973 ± 0.003 |
| − robust error normalisation (raw |e|)           |       3 | 0.762 ± 0.010 | 0.282 ± 0.010 | 0.774 ± 0.031  | 0.681 ± 0.058 |
| − conv temporal encoder (linear, GDN-style)      |       3 | 0.845 ± 0.010 | 0.447 ± 0.009 | 0.672 ± 0.008  | 0.922 ± 0.026 |
| − graph message passing                          |       3 | 0.827 ± 0.002 | 0.342 ± 0.011 | 0.629 ± 0.025  | 0.949 ± 0.004 |
| − residual (delta) forecasting                   |       3 | 0.823 ± 0.009 | 0.361 ± 0.011 | 0.627 ± 0.022  | 0.882 ± 0.020 |
| − private graph (all parameters shared = FedAvg) |       3 | 0.848 ± 0.005 | 0.421 ± 0.016 | 0.638 ± 0.027  | 0.978 ± 0.002 |