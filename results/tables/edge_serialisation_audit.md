Columns whose string format depends on the label (ML-EdgeIIoT-dataset.csv).

| column            | normal_dominant_format   |   normal_share | attack_dominant_format   |   attack_share |   format_only_accuracy |
|:------------------|:-------------------------|---------------:|:-------------------------|---------------:|-----------------------:|
| dns.qry.name.len  | int                      |       0.998807 | float                    |       1        |               1        |
| mqtt.conack.flags | int                      |       0.946957 | float                    |       1        |               1        |
| mqtt.msg          | int                      |       0.948726 | float                    |       1        |               1        |
| mqtt.protoname    | int                      |       0.948562 | float                    |       1        |               1        |
| mqtt.topic        | int                      |       0.948726 | float                    |       1        |               1        |
| tcp.options       | int                      |       0.895148 | text                     |       0.574776 |               0.948074 |