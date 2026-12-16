Name-only baselines and loop-level bootstrap CIs (positives resampled by loop, negatives i.i.d., 2000 replicates). For raw data the CI is the mean of the per-client CI bounds. Heuristics fixed before scoring: 'same number' = the device names end in the same number; '+ letter' adds 0.5 for the same first letter.

| dataset   | attacker                              |   loop pairs |   candidates |   loop-AUC | 95% loop-bootstrap CI   |
|:----------|:--------------------------------------|-------------:|-------------:|-----------:|:------------------------|
| HAI 21.03 | name: same number                     |           45 |          482 |      0.557 | [0.494, 0.662]          |
| HAI 21.03 | name: same number + letter            |           45 |          482 |      0.58  | [0.509, 0.692]          |
| HAI 21.03 | raw data: |corr|, client mean of AUCs |           45 |          482 |      0.671 | [0.523, 0.839]          |
| HAI 23.05 | name: same number                     |           38 |          496 |      0.579 | [0.490, 0.732]          |
| HAI 23.05 | name: same number + letter            |           38 |          496 |      0.657 | [0.554, 0.788]          |
| HAI 23.05 | raw data: |corr|, client mean of AUCs |           38 |          496 |      0.701 | [0.591, 0.840]          |
| BATADAL   | name: same number                     |           51 |          600 |      0.522 | [0.470, 0.647]          |
| BATADAL   | name: same number + letter            |           51 |          600 |      0.52  | [0.449, 0.634]          |
| BATADAL   | name: number distance (BATADAL)       |           51 |          600 |      0.686 | [0.629, 0.745]          |
| BATADAL   | raw data: |corr|, client mean of AUCs |           51 |          600 |      0.582 | [0.409, 0.774]          |