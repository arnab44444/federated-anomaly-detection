# ToN-IoT (processed IoT telemetry) audit

Random stratified 70/30 split, HistGradientBoosting, seeds [0, 1, 2] (mean ± std ROC-AUC).

| Device | Features | Rows | Attack share | Dup. rows (features+label) | Conflicting-label rows | AUC timestamp only | AUC values only | AUC values + timestamp |
|---|---|---|---|---|---|---|---|---|
| Fridge | 2 | 587,076 | 0.147 | 0.999 | 1.000 | 0.998 ± 0.000 | 0.498 ± 0.001 | 0.998 ± 0.000 |
| Garage_Door | 2 | 570,111 | 0.133 | 1.000 | 0.330 | 0.998 ± 0.000 | 0.886 ± 0.000 | 0.998 ± 0.000 |
| GPS_Tracker | 2 | 595,686 | 0.137 | 0.085 | 0.004 | 0.998 ± 0.000 | 0.850 ± 0.000 | 0.999 ± 0.000 |
| Modbus | 4 | 287,194 | 0.224 | 0.607 | 0.014 | 0.999 ± 0.000 | 0.655 ± 0.001 | 0.999 ± 0.000 |
| Motion_Light | 2 | 452,262 | 0.141 | 1.000 | 1.000 | 0.998 ± 0.000 | 0.499 ± 0.002 | 0.998 ± 0.000 |
| Thermostat | 2 | 437,607 | 0.129 | 0.142 | 0.056 | 0.999 ± 0.000 | 0.505 ± 0.004 | 0.999 ± 0.000 |
| Weather | 3 | 650,242 | 0.139 | 0.119 | 0.000 | 0.998 ± 0.000 | 0.847 ± 0.001 | 0.999 ± 0.000 |

Timestamp overlap across the 7 devices: 400,544 distinct timestamps, 29,717 common to all devices, 41.145% present in at least 4 devices.
Blank rows (no timestamp, all labelled normal) were dropped before the analysis: Garage_Door 21,335, Thermostat 4,621.

| Device | Time-of-day-only AUC | Normal hours before first attack | Exact duplicate rows | Attack types |
|---|---|---|---|---|
| Fridge | 0.820 ± 0.001 | 595.2 | 0.230 | backdoor (35,568), password (28,425), ddos (10,233), injection (7,079), ransomware (2,902), xss (2,042) |
| Garage_Door | 0.833 ± 0.001 | 559.7 | 0.654 | backdoor (35,568), password (19,287), ddos (10,230), injection (6,331), ransomware (2,902), xss (1,156), scanning (529) |
| GPS_Tracker | 0.808 ± 0.000 | 559.7 | 0.081 | backdoor (35,571), password (25,176), ddos (10,226), injection (6,904), ransomware (2,833), xss (577), scanning (550) |
| Modbus | 0.755 ± 0.000 | 559.7 | 0.021 | backdoor (40,011), password (18,115), injection (5,186), scanning (529), xss (498) |
| Motion_Light | 0.813 ± 0.001 | 595.2 | 0.508 | backdoor (28,209), password (17,521), ddos (8,121), injection (5,595), ransomware (2,264), scanning (1,775), xss (449) |
| Thermostat | 0.840 ± 0.001 | 559.7 | 0.110 | backdoor (35,568), injection (9,498), password (8,435), ransomware (2,264), xss (449), scanning (61) |
| Weather | 0.803 ± 0.001 | 559.7 | 0.076 | backdoor (35,641), password (25,715), ddos (15,182), injection (9,726), ransomware (2,865), xss (866), scanning (529) |
