Effect of the serialisation artifact (3 seeds).

| Preprocessing             | Best single feature   | Best single-feature AUC   | Supervised MLP F1   | Supervised MLP AUC   | AE AUC-ROC    | AE AUC-PR     | AE F1         |
|:--------------------------|:----------------------|:--------------------------|:--------------------|:---------------------|:--------------|:--------------|:--------------|
| legacy (artifact present) | mqtt.topic_0.0        | 1.000 ± 0.000             | 1.000 ± 0.000       | 1.000 ± 0.000        | 0.998 ± 0.001 | 0.998 ± 0.001 | 0.999 ± 0.000 |
| artifact fixed            | tcp.seq               | 0.656 ± 0.003             | 0.948 ± 0.000       | 0.907 ± 0.000        | 0.728 ± 0.007 | 0.944 ± 0.002 | 0.668 ± 0.001 |