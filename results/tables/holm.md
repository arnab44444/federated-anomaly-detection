Holm-corrected p-values. Paper family (every test the manuscript uses): m = 55, 36 significant at 0.05 before and 6 after correction. All tests in the evidence tables: m = 158, 92 before / 8 after. Event-level bootstrap comparisons: m = 42, 23 before / 16 after.

| Setting   | Dataset   | Comparison                                 | Metric       |      Δ |   p (raw) |   p (Holm, paper family) | significant raw / Holm   |
|:----------|:----------|:-------------------------------------------|:-------------|-------:|----------:|-------------------------:|:-------------------------|
| tuned     | BATADAL   | Hybrid local vs GRU FedPG                  | AUC-PR       | -0.14  |    0.0001 |                   0.0039 | yes / yes                |
| tuned     | HAI 23.05 | ST-GNN FedPG vs GRU FedPG (event recall)   | event recall | -0.248 |    0.0004 |                   0.0208 | yes / yes                |
| default   | HAI 21.03 | Shared GRU vs private ST-GNN               | AUC-PR       |  0.14  |    0.0005 |                   0.0243 | yes / yes                |
| default   | BATADAL   | ST-GNN FedPG vs GRU local                  | AUC-PR       | -0.154 |    0.0005 |                   0.0277 | yes / yes                |
| tuned     | HAI 23.05 | GRU: gain from federation                  | AUC-PR       |  0.103 |    0.0005 |                   0.0277 | yes / yes                |
| default   | BATADAL   | Shared GRU vs private ST-GNN               | AUC-PR       |  0.204 |    0.0008 |                   0.039  | yes / yes                |
| default   | BATADAL   | GRU FedPG vs GRU local                     | AUC-PR       |  0.044 |    0.0014 |                   0.0703 | yes / no                 |
| default   | HAI 21.03 | GRU: gain from federation                  | AUC-PR       |  0.202 |    0.0019 |                   0.0925 | yes / no                 |
| tuned     | HAI 23.05 | GRU: cost of privacy                       | AUC-PR       |  0.096 |    0.002  |                   0.0951 | yes / no                 |
| default   | BATADAL   | ST-GNN: cost of privacy                    | AUC-PR       | -0.012 |    0.0022 |                   0.1027 | yes / no                 |
| default   | BATADAL   | GRU: gain from federation                  | AUC-PR       |  0.05  |    0.0023 |                   0.1027 | yes / no                 |
| tuned     | HAI 21.03 | ST-GNN FedPG vs GRU FedPG (event recall)   | event recall | -0.232 |    0.0023 |                   0.1034 | yes / no                 |
| default   | HAI 23.05 | GRU: cost of privacy                       | AUC-PR       |  0.107 |    0.0026 |                   0.1119 | yes / no                 |
| tuned     | HAI 23.05 | Shared GRU vs private ST-GNN               | AUC-PR       |  0.113 |    0.0031 |                   0.1308 | yes / no                 |
| default   | HAI 23.05 | GRU: gain from federation                  | AUC-PR       |  0.111 |    0.0035 |                   0.1445 | yes / no                 |
| tuned     | HAI 21.03 | ST-GNN FedPG vs GRU FedPG (AUC-ROC)        | AUC-ROC      |  0.054 |    0.0043 |                   0.1722 | yes / no                 |
| tuned     | HAI 21.03 | GRU: gain from federation                  | AUC-PR       |  0.199 |    0.0047 |                   0.1836 | yes / no                 |
| default   | HAI 21.03 | GRU: cost of privacy                       | AUC-PR       |  0.172 |    0.0049 |                   0.1878 | yes / no                 |
| default   | HAI 21.03 | ST-GNN FedPG vs GRU FedPG (AC@1, Wilcoxon) | AC@1         |  0.087 |    0.0057 |                   0.212  | yes / no                 |
| tuned     | HAI 21.03 | GRU: cost of privacy                       | AUC-PR       |  0.14  |    0.0065 |                   0.2331 | yes / no                 |
| tuned     | BATADAL   | ST-GNN FedPG vs GRU FedPG                  | AUC-PR       | -0.203 |    0.0066 |                   0.2331 | yes / no                 |
| default   | HAI 21.03 | GDN: cost of privacy                       | AUC-PR       |  0.173 |    0.0075 |                   0.2564 | yes / no                 |
| tuned     | BATADAL   | Shared GRU vs private ST-GNN               | AUC-PR       |  0.207 |    0.0082 |                   0.2702 | yes / no                 |
| tuned     | HAI 21.03 | Shared GRU vs private ST-GNN               | AUC-PR       |  0.143 |    0.0089 |                   0.2847 | yes / no                 |
| default   | HAI 21.03 | ST-GNN FedPG vs GRU local                  | AUC-PR       |  0.062 |    0.0097 |                   0.3004 | yes / no                 |
| tuned     | BATADAL   | ST-GNN FedPG vs GRU FedPG (AUC-ROC)        | AUC-ROC      | -0.126 |    0.0117 |                   0.3515 | yes / no                 |
| default   | HAI 23.05 | Shared GRU vs private ST-GNN               | AUC-PR       |  0.096 |    0.0139 |                   0.404  | yes / no                 |
| default   | HAI 21.03 | ST-GNN: cost of privacy                    | AUC-PR       |  0.014 |    0.0189 |                   0.53   | yes / no                 |
| tuned     | BATADAL   | GRU: gain from federation                  | AUC-PR       |  0.055 |    0.0199 |                   0.5384 | yes / no                 |
| tuned     | BATADAL   | Hybrid FedPG vs GRU FedPG                  | AUC-PR       | -0.051 |    0.0205 |                   0.5384 | yes / no                 |
| tuned     | HAI 21.03 | Hybrid local vs GRU FedPG                  | AUC-PR       |  0.041 |    0.0223 |                   0.5571 | yes / no                 |
| default   | HAI 21.03 | GRU FedPG vs GRU local                     | AUC-PR       |  0.031 |    0.0296 |                   0.7111 | yes / no                 |
| tuned     | HAI 21.03 | GRU FedPG vs GRU local                     | AUC-PR       |  0.059 |    0.0318 |                   0.7309 | yes / no                 |
| tuned     | BATADAL   | GRU FedPG vs GRU local                     | AUC-PR       |  0.051 |    0.0332 |                   0.7309 | yes / no                 |
| tuned     | HAI 21.03 | Hybrid: cost of privacy                    | AUC-PR       |  0.031 |    0.0365 |                   0.7663 | yes / no                 |
| tuned     | BATADAL   | Hybrid: cost of privacy                    | AUC-PR       |  0.012 |    0.0476 |                   0.9521 | yes / no                 |
| default   | BATADAL   | GRU: cost of privacy                       | AUC-PR       |  0.006 |    0.0521 |                   0.9894 | no / no                  |
| tuned     | HAI 23.05 | Hybrid local vs GRU FedPG                  | AUC-PR       |  0.033 |    0.0588 |                   1      | no / no                  |
| tuned     | HAI 23.05 | ST-GNN FedPG vs GRU FedPG (AUC-ROC)        | AUC-ROC      |  0.025 |    0.0736 |                   1      | no / no                  |
| default   | HAI 23.05 | ST-GNN: cost of privacy                    | AUC-PR       | -0.008 |    0.0743 |                   1      | no / no                  |
| default   | HAI 23.05 | GDN: cost of privacy                       | AUC-PR       |  0.066 |    0.0831 |                   1      | no / no                  |
| tuned     | HAI 21.03 | ST-GNN: cost of privacy                    | AUC-PR       |  0.018 |    0.0836 |                   1      | no / no                  |
| tuned     | HAI 23.05 | GRU FedPG vs GRU local                     | AUC-PR       |  0.007 |    0.0844 |                   1      | no / no                  |
| tuned     | BATADAL   | ST-GNN FedPG vs GRU FedPG (event recall)   | event recall | -0.131 |    0.115  |                   1      | no / no                  |
| tuned     | HAI 23.05 | ST-GNN FedPG vs GRU FedPG                  | AUC-PR       | -0.017 |    0.1443 |                   1      | no / no                  |
| tuned     | HAI 21.03 | Hybrid FedPG vs GRU FedPG                  | AUC-PR       |  0.032 |    0.1616 |                   1      | no / no                  |
| default   | HAI 23.05 | ST-GNN FedPG vs GRU local                  | AUC-PR       |  0.015 |    0.1728 |                   1      | no / no                  |
| tuned     | BATADAL   | ST-GNN: cost of privacy                    | AUC-PR       |  0.016 |    0.1877 |                   1      | no / no                  |
| default   | HAI 23.05 | GRU FedPG vs GRU local                     | AUC-PR       |  0.004 |    0.235  |                   1      | no / no                  |
| default   | BATADAL   | GDN: cost of privacy                       | AUC-PR       | -0.003 |    0.4874 |                   1      | no / no                  |
| tuned     | BATADAL   | GRU: cost of privacy                       | AUC-PR       |  0.004 |    0.5985 |                   1      | no / no                  |
| tuned     | HAI 23.05 | Hybrid FedPG vs GRU FedPG                  | AUC-PR       |  0.006 |    0.6709 |                   1      | no / no                  |
| tuned     | HAI 23.05 | ST-GNN: cost of privacy                    | AUC-PR       |  0.002 |    0.7104 |                   1      | no / no                  |
| tuned     | HAI 21.03 | ST-GNN FedPG vs GRU FedPG                  | AUC-PR       | -0.003 |    0.7657 |                   1      | no / no                  |
| tuned     | HAI 23.05 | Hybrid: cost of privacy                    | AUC-PR       | -0.001 |    0.8428 |                   1      | no / no                  |