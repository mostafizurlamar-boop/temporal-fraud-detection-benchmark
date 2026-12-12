# Temporal Fraud Detection Benchmark: method

## The question

A screening model is trained on transactions whose outcomes are already known and then applied to transactions that arrive later. Vendors, prices, payment channels and the behaviour being screened for all change in the meantime. The benchmark measures how a model's usefulness changes over that time.

A random train/test split cannot answer this. It mixes past and future transactions, so the model is tested on the same period it learned from, and the result is usually more favourable than anything the model would achieve in use. The benchmark therefore splits by date.

## Design

1. **Order the data by date.** Transactions before the training cut-off (`--train-end`) form the initial training window. If no cut-off is given, the first half of the periods in the file is used.
2. **Build features that look backwards only.** Each feature for a transaction uses that transaction and earlier payments to the same vendor. The feature list is in `tfdbench/features.py` and is printed in every report. A test confirms that removing later transactions leaves earlier features unchanged.
3. **Train the baseline.** A logistic regression on standardised features with classes weighted to offset imbalance. It is intentionally plain: the benchmark is about the evaluation, and a simple model gives a reference that others can reproduce and try to beat.
4. **Evaluate period by period.** Every month or quarter after the cut-off is scored separately and in order.

## Approaches compared

| Name in the report | What it does |
|---|---|
| Trained once | Fits the baseline on the initial training window and never updates it. |
| Retrained each period | Refits the baseline before each period, on all labelled transactions old enough for their outcomes to be known. |
| Largest amounts first (no model) | Ranks transactions by amount. A model that cannot beat this adds little. |

### Label delay

Review outcomes are not known the moment a payment is made. The retrained model may use a transaction's label only after `--label-delay` periods have passed (default 1). With monthly periods and the default, the model that scores March was trained on transactions up to the end of January. The retrained model never trains on less than the initial window, so in the first evaluation periods it is identical to the model trained once.

Set the delay to match how long reviews take at your institution. A delay that is too short overstates the benefit of retraining.

## Measures

**Alert volume.** The number of transactions at or above the alert threshold in a period. The threshold is set once so that a chosen share (`--alert-rate`, default 2%) of training-window transactions are flagged, then held fixed. Alert volume is reported for every period whether or not labels exist, because unlabelled transactions still take reviewer time.

**Precision.** Of the alerts whose outcome is known, the share that were known positives.

**Recall.** Of the known positives in the period, the share that received an alert.

**Precision and recall within review capacity.** The same two measures when a reviewer examines only the `--review-capacity` highest-scoring transactions in the period (default 25).

**Average precision.** A threshold-free summary of how well known positives are ranked above other transactions.

### Reviewer workload

Alert counts are converted into the terms a review team plans with.

| Measure | Meaning |
|---|---|
| Review hours | Alerts multiplied by `--minutes-per-alert` (default 20). The figure is an assumption supplied to the run. Replace it with one from your own review records. |
| Alerts over capacity | Alerts in the period beyond `--review-capacity`. |
| Alerts reviewed per known positive found | Alerts with a known outcome divided by the known positives among them. |
| Alerts needed to reach 50% or 80% recall | Working down from the highest score, the number of transactions a reviewer must examine before half, or four-fifths, of the period's known positives have been seen. This does not depend on the threshold. |

The last three need labels and are withheld under the same rule as precision and recall.

### When precision and recall are reported

They are computed only from transactions with a known label, and only for periods in which at least `--min-label-coverage` of transactions (default 80%) have one and at least one known positive exists. Otherwise the report shows `n/a` and says why.

## Reproducibility

- The report states the data file's SHA-256, every setting, and the library versions.
- Output files carry no timestamp. The same inputs, settings and library versions produce identical files, which a test checks.
- Different versions of NumPy, SciPy or scikit-learn can change model scores in the last decimal places. A transaction sitting exactly at the threshold may then move across it. Quote the versions printed in the report when sharing results.

## Limitations

- **Labels are incomplete by nature.** Improper payments that were never detected are labelled negative. Measured recall is an upper bound on true recall, and measured precision counts as false alarms some alerts that might have been confirmed had they been reviewed.
- **Selective labels.** Where labels exist only for payments that an earlier system flagged, the labelled set is not representative, and precision and recall inherit that bias.
- **Small numbers.** A period may hold only a few dozen known positives. Period-to-period differences of a few points are within chance variation. The report gives counts next to every rate so readers can judge this.
- **One baseline.** A different model may hold up better or worse over time. The benchmark provides the comparison; it does not identify the best model.
- **One file.** Results describe the file analysed. They do not transfer to another institution, period or payment system.
- **Synthetic example.** The example report uses synthetic data in which the change over time was designed in. It demonstrates the method, not real-world model behaviour. See [synthetic_data.md](synthetic_data.md).

## Using the Python interface

```python
from tfdbench import BenchmarkConfig, run_benchmark, write_outputs
from tfdbench.io import file_sha256, load_transactions

path = "examples/data/synthetic_payments.csv"
df = load_transactions(path, require_label=True)
result = run_benchmark(df, BenchmarkConfig(train_end="2024-01-01", review_capacity=25))

print(result.metrics.head())
write_outputs(result, "out/benchmark", path, file_sha256(path))
```
