Residual-forecast experiment (pre-specified): same configuration with and without residual forecast, same hardware (Kaggle T4 GPU for HAI, Kaggle CPU for BATADAL). Failing site: point-wise FPR > 0.2 at the validation threshold (site = seed x client). Paired t-test over 3 seeds (descriptive).

| Dataset   | Variant                        | Reference                   | AUC-PR variant   | AUC-PR reference   |      Δ | p      | failing sites variant / reference   |   seeds |
|:----------|:-------------------------------|:----------------------------|:-----------------|:-------------------|-------:|:-------|:------------------------------------|--------:|
| HAI 21.03 | GRU + FedAvg, residual         | GRU + FedAvg, no residual   | 0.313 ± 0.004    | 0.547 ± 0.017      | -0.234 | 0.004  | 0 / 0 of 18                         |       3 |
| HAI 21.03 | GRU + FedPG, residual          | GRU + FedPG, no residual    | 0.248 ± 0.003    | 0.392 ± 0.004      | -0.144 | 0.001  | 0 / 6 of 18                         |       3 |
| HAI 21.03 | GRU local-only, residual       | GRU local-only, no residual | 0.283 ± 0.001    | 0.348 ± 0.001      | -0.065 | <0.001 | 0 / 9 of 18                         |       3 |
| HAI 21.03 | GRU-PG + FedPG, no residual    | GRU-PG + FedPG, residual    | 0.357 ± 0.007    | 0.273 ± 0.007      |  0.084 | 0.012  | 9 / 0 of 18                         |       3 |
| HAI 21.03 | GRU-PG local-only, no residual | GRU-PG local-only, residual | 0.334 ± 0.009    | 0.277 ± 0.000      |  0.057 | 0.012  | 9 / 0 of 18                         |       3 |
| HAI 23.05 | GRU + FedAvg, residual         | GRU + FedAvg, no residual   | 0.226 ± 0.002    | 0.317 ± 0.006      | -0.092 | 0.003  | 0 / 0 of 24                         |       3 |
| HAI 23.05 | GRU + FedPG, residual          | GRU + FedPG, no residual    | 0.221 ± 0.002    | 0.224 ± 0.004      | -0.004 | 0.305  | 0 / 8 of 24                         |       3 |
| HAI 23.05 | GRU local-only, residual       | GRU local-only, no residual | 0.231 ± 0.002    | 0.216 ± 0.001      |  0.015 | 0.002  | 0 / 11 of 24                        |       3 |
| HAI 23.05 | GRU-PG + FedPG, no residual    | GRU-PG + FedPG, residual    | 0.205 ± 0.004    | 0.224 ± 0.001      | -0.019 | 0.030  | 11 / 0 of 24                        |       3 |
| HAI 23.05 | GRU-PG local-only, no residual | GRU-PG local-only, residual | 0.199 ± 0.005    | 0.228 ± 0.000      | -0.029 | 0.015  | 10 / 0 of 24                        |       3 |
| BATADAL   | GRU + FedAvg, residual         | GRU + FedAvg, no residual   | 0.592 ± 0.005    | 0.704 ± 0.006      | -0.112 | 0.002  | 0 / 0 of 12                         |       3 |
| BATADAL   | GRU + FedPG, residual          | GRU + FedPG, no residual    | 0.591 ± 0.011    | 0.700 ± 0.004      | -0.11  | 0.008  | 0 / 0 of 12                         |       3 |
| BATADAL   | GRU local-only, residual       | GRU local-only, no residual | 0.564 ± 0.006    | 0.647 ± 0.008      | -0.083 | 0.013  | 0 / 0 of 12                         |       3 |