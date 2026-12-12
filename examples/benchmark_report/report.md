# Temporal Fraud Detection Benchmark: results report

> This report measures how a screening model built on older transactions performs on later transactions. The alerts it counts are screening leads for human review. They are not findings of fraud, and the results describe only the data file named below.

## Summary

- **Data:** 17,834 transactions to 442 vendors, dated 2023-01-02 to 2024-12-31. 90.0% have a known label; 477 are known positives (3.0% of labelled transactions).
- **Design:** the baseline model was trained on the 7,967 labelled transactions dated before 2024-01-01 (179 known positives) and evaluated on 12 later months, 2024-01 to 2024-12.
- **Trained once:** recall at the fixed threshold was 41.7% in 2024-01 and 46.3% in 2024-10; precision was 62.5% and 59.4%. The threshold raised 16 alerts in 2024-01 and 32 in 2024-10. Average precision was 0.714 and 0.572 (mean over labelled periods 0.601).
- **Retrained each period:** recall at the fixed threshold was 41.7% in 2024-01 and 53.7% in 2024-10; precision was 62.5% and 75.9%. The threshold raised 16 alerts in 2024-01 and 29 in 2024-10. Average precision was 0.714 and 0.730 (mean over labelled periods 0.713).
- **Note:** Precision and recall are withheld for 2024-11, 2024-12 because fewer than 80% of transactions in the period have a known label, or no known positives are present. Alert counts are still reported.

## What was compared

| Approach | Description |
|---|---|
| Trained once | Logistic regression fitted once on labelled transactions before 2024-01-01, then left unchanged. |
| Retrained each period | The same model refitted before each month on all labelled transactions at least 1 month(s) old, allowing time for outcomes to become known. |
| Largest amounts first (no model) | Transactions ranked by amount. A reference point: a model should do better than this. |

Two ways of turning scores into a reviewer's workload are reported:

- **Fixed threshold.** The alert threshold is set so that 2.0% of training-window transactions are flagged, and is then held fixed. The number of alerts in later periods is free to rise or fall as transaction patterns change.
- **Fixed capacity.** A reviewer examines the 25 highest-scoring transactions each month, whatever their scores.

## Recall over time

Share of known positives that received an alert at the fixed threshold.

![Recall at the fixed threshold by period](recall_by_period.svg)

| Period | Known positives | Trained once | Retrained each period | Largest amounts first (no model) |
|---|---|---|---|---|
| 2024-01 | 24 | 41.7% | 41.7% | 25.0% |
| 2024-02 | 21 | 81.0% | 81.0% | 14.3% |
| 2024-03 | 31 | 35.5% | 35.5% | 9.7% |
| 2024-04 | 31 | 32.3% | 29.0% | 6.5% |
| 2024-05 | 29 | 65.5% | 41.4% | 6.9% |
| 2024-06 | 27 | 66.7% | 74.1% | 14.8% |
| 2024-07 | 30 | 40.0% | 33.3% | 6.7% |
| 2024-08 | 32 | 53.1% | 46.9% | 3.1% |
| 2024-09 | 32 | 34.4% | 53.1% | 9.4% |
| 2024-10 | 41 | 46.3% | 53.7% | 4.9% |
| 2024-11 | 0 | n/a | n/a | n/a |
| 2024-12 | 0 | n/a | n/a | n/a |

## Ranking quality over time

Average precision summarises how well each approach ranks known positives above other transactions, across every possible threshold (1.0 is a perfect ranking). It does not depend on the alert threshold or on review capacity.

![Average precision by period](average_precision_by_period.svg)

| Period | Trained once | Retrained each period | Largest amounts first (no model) |
|---|---|---|---|
| 2024-01 | 0.714 | 0.714 | 0.224 |
| 2024-02 | 0.857 | 0.857 | 0.194 |
| 2024-03 | 0.566 | 0.553 | 0.172 |
| 2024-04 | 0.359 | 0.351 | 0.122 |
| 2024-05 | 0.651 | 0.750 | 0.071 |
| 2024-06 | 0.754 | 0.880 | 0.197 |
| 2024-07 | 0.516 | 0.627 | 0.108 |
| 2024-08 | 0.574 | 0.884 | 0.083 |
| 2024-09 | 0.450 | 0.785 | 0.121 |
| 2024-10 | 0.572 | 0.730 | 0.124 |
| 2024-11 | n/a | n/a | n/a |
| 2024-12 | n/a | n/a | n/a |

## Alerts a reviewer would need to examine

Number of transactions at or above the fixed threshold in each period.

![Alerts at the fixed threshold by period](alerts_by_period.svg)

| Period | Transactions | Trained once | Retrained each period | Largest amounts first (no model) |
|---|---|---|---|---|
| 2024-01 | 725 | 16 | 16 | 15 |
| 2024-02 | 742 | 21 | 21 | 13 |
| 2024-03 | 764 | 16 | 15 | 13 |
| 2024-04 | 795 | 14 | 13 | 12 |
| 2024-05 | 783 | 24 | 15 | 16 |
| 2024-06 | 848 | 23 | 25 | 11 |
| 2024-07 | 808 | 19 | 14 | 17 |
| 2024-08 | 834 | 22 | 16 | 23 |
| 2024-09 | 859 | 18 | 19 | 21 |
| 2024-10 | 924 | 32 | 29 | 14 |
| 2024-11 | 894 | 15 | 17 | 19 |
| 2024-12 | 891 | 24 | 21 | 14 |

## Reviewer workload

Review capacity is set at 25 alerts per month, and each alert is assumed to take 20 minutes to review. Both figures are inputs to this run, not measurements. Replace them with figures from your own review records.

**Trained once**

| Period | Alerts | Review hours | Alerts over capacity | Alerts reviewed per known positive found | Alerts needed to reach 50% recall | Alerts needed to reach 80% recall |
|---|---|---|---|---|---|---|
| 2024-01 | 16 | 5.3 | 0 | 1.6 | 18 | 32 |
| 2024-02 | 21 | 7.0 | 0 | 1.2 | 14 | 21 |
| 2024-03 | 16 | 5.3 | 0 | 1.5 | 27 | 155 |
| 2024-04 | 14 | 4.7 | 0 | 1.4 | 45 | 668 |
| 2024-05 | 24 | 8.0 | 0 | 1.3 | 19 | 99 |
| 2024-06 | 23 | 7.7 | 0 | 1.3 | 14 | 38 |
| 2024-07 | 19 | 6.3 | 0 | 1.6 | 23 | 289 |
| 2024-08 | 22 | 7.3 | 0 | 1.3 | 19 | 681 |
| 2024-09 | 18 | 6.0 | 0 | 1.6 | 33 | 467 |
| 2024-10 | 32 | 10.7 | 7 | 1.7 | 34 | 566 |
| 2024-11 | 15 | 5.0 | 0 | n/a | n/a | n/a |
| 2024-12 | 24 | 8.0 | 0 | n/a | n/a | n/a |

Total review time across 12 periods: 81.3 hours. Alerts exceeded capacity in 1 of 12 periods.

**Retrained each period**

| Period | Alerts | Review hours | Alerts over capacity | Alerts reviewed per known positive found | Alerts needed to reach 50% recall | Alerts needed to reach 80% recall |
|---|---|---|---|---|---|---|
| 2024-01 | 16 | 5.3 | 0 | 1.6 | 18 | 32 |
| 2024-02 | 21 | 7.0 | 0 | 1.2 | 14 | 21 |
| 2024-03 | 15 | 5.0 | 0 | 1.4 | 27 | 194 |
| 2024-04 | 13 | 4.3 | 0 | 1.4 | 43 | 723 |
| 2024-05 | 15 | 5.0 | 0 | 1.2 | 19 | 29 |
| 2024-06 | 25 | 8.3 | 0 | 1.2 | 15 | 27 |
| 2024-07 | 14 | 4.7 | 0 | 1.4 | 26 | 64 |
| 2024-08 | 16 | 5.3 | 0 | 1.1 | 17 | 37 |
| 2024-09 | 19 | 6.3 | 0 | 1.1 | 18 | 42 |
| 2024-10 | 29 | 9.7 | 4 | 1.3 | 27 | 57 |
| 2024-11 | 17 | 5.7 | 0 | n/a | n/a | n/a |
| 2024-12 | 21 | 7.0 | 0 | n/a | n/a | n/a |

Total review time across 12 periods: 73.7 hours. Alerts exceeded capacity in 1 of 12 periods.

The last two columns do not depend on the threshold. They give the number of transactions a reviewer would have to work through, starting from the highest score, before reaching half or four-fifths of the period's known positives.

## Detail: trained once

| Period | Transactions | Label coverage | Known positives | Alerts | Precision | Recall | Precision in top 25 | Recall in top 25 | Average precision |
|---|---|---|---|---|---|---|---|---|---|
| 2024-01 | 725 | 100.0% | 24 | 16 | 62.5% | 41.7% | 68.0% | 70.8% | 0.714 |
| 2024-02 | 742 | 100.0% | 21 | 21 | 81.0% | 81.0% | 76.0% | 90.5% | 0.857 |
| 2024-03 | 764 | 100.0% | 31 | 16 | 68.8% | 35.5% | 60.0% | 48.4% | 0.566 |
| 2024-04 | 795 | 100.0% | 31 | 14 | 71.4% | 32.3% | 48.0% | 38.7% | 0.359 |
| 2024-05 | 783 | 100.0% | 29 | 24 | 79.2% | 65.5% | 80.0% | 69.0% | 0.651 |
| 2024-06 | 848 | 100.0% | 27 | 23 | 78.3% | 66.7% | 72.0% | 66.7% | 0.754 |
| 2024-07 | 808 | 100.0% | 30 | 19 | 63.2% | 40.0% | 60.0% | 50.0% | 0.516 |
| 2024-08 | 834 | 100.0% | 32 | 22 | 77.3% | 53.1% | 68.0% | 53.1% | 0.574 |
| 2024-09 | 859 | 100.0% | 32 | 18 | 61.1% | 34.4% | 56.0% | 43.8% | 0.450 |
| 2024-10 | 924 | 100.0% | 41 | 32 | 59.4% | 46.3% | 72.0% | 43.9% | 0.572 |
| 2024-11 | 894 | 0.0% | 0 | 15 | n/a | n/a | n/a | n/a | n/a |
| 2024-12 | 891 | 0.0% | 0 | 24 | n/a | n/a | n/a | n/a | n/a |

Across the 10 periods with reliable labels: precision 70.2%, recall 48.3%, recall within the top 25 per period 55.4%. Mean alerts per period across all 12 periods: 20.3.

## Detail: retrained each period

| Period | Transactions | Label coverage | Known positives | Alerts | Precision | Recall | Precision in top 25 | Recall in top 25 | Average precision |
|---|---|---|---|---|---|---|---|---|---|
| 2024-01 | 725 | 100.0% | 24 | 16 | 62.5% | 41.7% | 68.0% | 70.8% | 0.714 |
| 2024-02 | 742 | 100.0% | 21 | 21 | 81.0% | 81.0% | 76.0% | 90.5% | 0.857 |
| 2024-03 | 764 | 100.0% | 31 | 15 | 73.3% | 35.5% | 56.0% | 45.2% | 0.553 |
| 2024-04 | 795 | 100.0% | 31 | 13 | 69.2% | 29.0% | 52.0% | 41.9% | 0.351 |
| 2024-05 | 783 | 100.0% | 29 | 15 | 80.0% | 41.4% | 80.0% | 69.0% | 0.750 |
| 2024-06 | 848 | 100.0% | 27 | 25 | 80.0% | 74.1% | 80.0% | 74.1% | 0.880 |
| 2024-07 | 808 | 100.0% | 30 | 14 | 71.4% | 33.3% | 56.0% | 46.7% | 0.627 |
| 2024-08 | 834 | 100.0% | 32 | 16 | 93.8% | 46.9% | 88.0% | 68.8% | 0.884 |
| 2024-09 | 859 | 100.0% | 32 | 19 | 89.5% | 53.1% | 76.0% | 59.4% | 0.785 |
| 2024-10 | 924 | 100.0% | 41 | 29 | 75.9% | 53.7% | 76.0% | 46.3% | 0.730 |
| 2024-11 | 894 | 0.0% | 0 | 17 | n/a | n/a | n/a | n/a | n/a |
| 2024-12 | 891 | 0.0% | 0 | 21 | n/a | n/a | n/a | n/a | n/a |

Across the 10 periods with reliable labels: precision 78.1%, recall 48.0%, recall within the top 25 per period 59.4%. Mean alerts per period across all 12 periods: 18.4.

## Detail: largest amounts first (no model)

| Period | Transactions | Label coverage | Known positives | Alerts | Precision | Recall | Precision in top 25 | Recall in top 25 | Average precision |
|---|---|---|---|---|---|---|---|---|---|
| 2024-01 | 725 | 100.0% | 24 | 15 | 40.0% | 25.0% | 32.0% | 33.3% | 0.224 |
| 2024-02 | 742 | 100.0% | 21 | 13 | 23.1% | 14.3% | 16.0% | 19.0% | 0.194 |
| 2024-03 | 764 | 100.0% | 31 | 13 | 23.1% | 9.7% | 16.0% | 12.9% | 0.172 |
| 2024-04 | 795 | 100.0% | 31 | 12 | 16.7% | 6.5% | 20.0% | 16.1% | 0.122 |
| 2024-05 | 783 | 100.0% | 29 | 16 | 12.5% | 6.9% | 8.0% | 6.9% | 0.071 |
| 2024-06 | 848 | 100.0% | 27 | 11 | 36.4% | 14.8% | 16.0% | 14.8% | 0.197 |
| 2024-07 | 808 | 100.0% | 30 | 17 | 11.8% | 6.7% | 12.0% | 10.0% | 0.108 |
| 2024-08 | 834 | 100.0% | 32 | 23 | 4.3% | 3.1% | 4.0% | 3.1% | 0.083 |
| 2024-09 | 859 | 100.0% | 32 | 21 | 14.3% | 9.4% | 12.0% | 9.4% | 0.121 |
| 2024-10 | 924 | 100.0% | 41 | 14 | 14.3% | 4.9% | 12.0% | 7.3% | 0.124 |
| 2024-11 | 894 | 0.0% | 0 | 19 | n/a | n/a | n/a | n/a | n/a |
| 2024-12 | 891 | 0.0% | 0 | 14 | n/a | n/a | n/a | n/a | n/a |

Across the 10 periods with reliable labels: precision 18.1%, recall 9.4%, recall within the top 25 per period 12.4%. Mean alerts per period across all 12 periods: 15.7.

## Baseline model

Logistic regression on standardised features, with classes weighted to offset imbalance. Coefficients below are for the model trained once; a larger absolute value means the feature moves the score more.

| Feature | Coefficient | Meaning |
|---|---|---|
| `amount_vs_vendor_median` | +3.131 | Log amount minus the median log amount of the vendor's earlier payments. |
| `vendor_first_payment` | +1.474 | 1 if this is the first payment to the vendor in the file. |
| `repeat_amount_30d` | +1.469 | 1 if the same vendor was paid the same amount in the preceding 30 days. |
| `is_round_amount` | -1.090 | 1 if the amount is a whole multiple of 100. |
| `vendor_age_days_log` | +0.905 | Log of the days since the vendor's first payment in the file. |
| `amount_log` | +0.573 | Natural log of the payment amount. |
| `days_since_prev_payment` | +0.412 | Days since the previous payment to the vendor (capped at 365). |
| `is_month_end` | -0.389 | 1 if the payment date is within the last three days of the month. |
| `vendor_payments_prev_30d` | -0.199 | Earlier payments to the vendor in the preceding 30 days. |
| `vendor_prior_payments_log` | -0.090 | Log of the number of earlier payments to the vendor. |
| `vendor_payments_prev_7d` | -0.050 | Earlier payments to the vendor in the preceding 7 days. |
| `is_weekend` | +0.045 | 1 if the payment date falls on a Saturday or Sunday. |

## How to read these results

- **Precision** is the share of alerts with a known outcome that were known positives. **Recall** is the share of known positives that received an alert.
- Precision and recall are computed only from transactions whose outcome is known. Where few outcomes are known the measures are withheld and shown as n/a.
- Labels record what has been confirmed so far. Improper payments that were never detected are recorded as negatives, so true recall is lower than measured recall by an unknown amount.
- Each period holds a small number of known positives. Differences of a few percentage points between periods or approaches are within the range of chance.
- A fall in recall for the model trained once shows that it fits later transactions less well. It does not by itself show why.
- Retraining assumes that outcomes become known within the stated delay. Where review takes longer, the benefit of retraining will be smaller than shown.
- Results on one data file do not establish how the model would perform on another organisation's payments.

## Reproducing this report

```
tfdbench run --data examples/data/synthetic_payments.csv --out examples/benchmark_report --train-end 2024-01-01 --period M --alert-rate 0.02 --review-capacity 25 --label-delay 1 --min-label-coverage 0.8 --minutes-per-alert 20 --seed 0
```

| Input | Value |
|---|---|
| Data file | `examples/data/synthetic_payments.csv` |
| SHA-256 | `9dd7cc459e2778fd170c9dd3120cb1bbaaacc3cef5a669257a5467307a89d752` |

| Software | Version |
|---|---|
| temporal-fraud-detection-benchmark | 0.1.0 |
| python | 3.12.10 |
| numpy | 2.5.4 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |

Files written alongside this report: `metrics_by_period.csv` (every number in the tables above), `scored_transactions.csv` (scores and alert flags for each transaction in the training and evaluation windows), `results.json` (settings, summary and metrics in machine-readable form), and the three charts. The report contains no timestamp, so a repeat run with the same inputs and library versions produces identical files.
