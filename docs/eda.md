# Synthetic apparel maintenance data

10,000 rows × 12 columns across 250 machines and 40 weekly snapshots. Dates range from 2025-01-05 to 2025-10-05.

## Failure in the next seven days

Each percentage uses machine-weeks as the denominator. Class 1 indicates failure.

```text
                     rows  percent
failure_next_7_days               
0                    9686    96.86
1                     314     3.14
```

## Machine mix

```text
                              rows  percent
machine_type                               
Buttonhole Machine            2000     20.0
Cutting Machine               2000     20.0
Flatlock Machine              2000     20.0
Overlock Machine              2000     20.0
Single Needle Sewing Machine  2000     20.0
```

## Column types and missing values

```text
                                      dtype  missing
machine_id                              str        0
observation_date             datetime64[us]        0
machine_type                            str        0
machine_age_years                   float64        0
running_hours                       float64        0
daily_operating_hours               float64        0
temperature_celsius                 float64        0
vibration_mm_s                      float64        0
motor_current_amps                  float64        0
days_since_last_maintenance           int64        0
previous_failure_count                int64        0
failure_next_7_days                   int64        0
```

## Numeric features

```text
                               count      mean       std      min      25%       50%       75%       max
machine_age_years            10000.0      6.66      3.42     0.56     3.47      6.78      9.82     12.74
running_hours                10000.0  17181.44  10382.26  1384.55  8251.72  15450.73  24124.30  48902.20
daily_operating_hours        10000.0      8.61      2.93     2.00     6.42      8.45     10.68     16.00
temperature_celsius          10000.0     47.63      5.92    28.00    43.58     47.50     51.76     69.13
vibration_mm_s               10000.0      2.15      0.88     0.38     1.49      2.05      2.73      6.23
motor_current_amps           10000.0      2.85      1.56     0.72     1.79      2.30      3.19      9.15
days_since_last_maintenance  10000.0     32.33     20.85     0.00    15.00     31.00     48.00     98.00
previous_failure_count       10000.0      5.74      3.75     0.00     3.00      5.00      8.00     18.00
```

## Observed rates

The charts show the share of rows with a failure in each group. These patterns reflect simulation assumptions and do not establish maintenance effects.

![Synthetic seven-day failure rates by type and service interval](failure_rates.png)
