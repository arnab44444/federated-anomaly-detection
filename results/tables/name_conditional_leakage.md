Loop-AUC conditional on the name heuristic: candidate pairs stratified by name score (HAI: same number + letter; BATADAL: tag-number distance), within-stratum AUCs combined with weights n_loop x n_non-loop; the name heuristic scores 0.5 by construction. Loop-level bootstrap, B = 2000. 'Beyond names' = 95% CI above 0.5 (rule fixed before running). Jacobian recomputed on the CPU.

| Dataset   | Signal                      |   Name-matched loop-AUC | 95% CI         | Beyond names   | Loop pairs used   |
|:----------|:----------------------------|------------------------:|:---------------|:---------------|:------------------|
| HAI 21.03 | GRU cosine, uploads         |                   0.686 | [0.535, 0.911] | yes            | 45/45             |
| HAI 21.03 | MLP cosine, uploads         |                   0.687 | [0.506, 0.927] | yes            | 45/45             |
| HAI 21.03 | GRU Jacobian, aggregate     |                   0.689 | [0.559, 0.859] | yes            | 45/45             |
| HAI 21.03 | MLP Jacobian, aggregate     |                   0.679 | [0.448, 0.934] | no             | 45/45             |
| HAI 21.03 | raw data |corr| (reference) |                   0.688 | [0.598, 0.808] | yes            | 45/45             |
| HAI 21.03 | name heuristic (check: 0.5) |                   0.5   | [0.500, 0.500] | –              | 45/45             |
| HAI 23.05 | GRU cosine, uploads         |                   0.709 | [0.642, 0.821] | yes            | 38/38             |
| HAI 23.05 | MLP cosine, uploads         |                   0.725 | [0.646, 0.835] | yes            | 38/38             |
| HAI 23.05 | GRU Jacobian, aggregate     |                   0.613 | [0.508, 0.801] | yes            | 38/38             |
| HAI 23.05 | MLP Jacobian, aggregate     |                   0.718 | [0.615, 0.876] | yes            | 38/38             |
| HAI 23.05 | raw data |corr| (reference) |                   0.718 | [0.620, 0.833] | yes            | 38/38             |
| HAI 23.05 | name heuristic (check: 0.5) |                   0.5   | [0.500, 0.500] | –              | 38/38             |
| BATADAL   | GRU cosine, uploads         |                   0.732 | [0.636, 0.795] | yes            | 51/51             |
| BATADAL   | MLP cosine, uploads         |                   0.767 | [0.713, 0.839] | yes            | 51/51             |
| BATADAL   | GRU Jacobian, aggregate     |                   0.745 | [0.645, 0.863] | yes            | 51/51             |
| BATADAL   | MLP Jacobian, aggregate     |                   0.779 | [0.684, 0.876] | yes            | 51/51             |
| BATADAL   | raw data |corr| (reference) |                   0.658 | [0.483, 0.805] | no             | 51/51             |
| BATADAL   | name heuristic (check: 0.5) |                   0.5   | [0.500, 0.500] | –              | 51/51             |