# Temporal Fraud Detection Benchmark

A fraud-screening model is built on past transactions and used on future ones. This benchmark measures what happens in between: it trains a baseline on older transactions, evaluates it on each later period in order, and reports how the result changes over time.

> **What the outputs mean.** A benchmark score describes how a model behaved on one file. An alert is a lead for a human reviewer. Neither is a finding of fraud, waste or abuse.

## Project status

| | |
|---|---|
| Current release | 0.1.0 |
| Maturity | Alpha. Interfaces may change. |
| Data used so far | Synthetic data only. No real payment or claims data. |
| Institutional use | None. It has not been piloted, adopted or endorsed by any institution. |

## Relationship to the toolkit

This repository is a standalone packaging of one component of the [Public Payment Integrity Toolkit](https://github.com/mostafizurlamar-boop/public-payment-integrity-toolkit), taken from toolkit release 0.3.0. The code is the same; only the package and command names differ. Install the toolkit instead if you want all five components together:

| Component | Standalone repository |
|---|---|
| Temporal Fraud Detection Benchmark | [temporal-fraud-detection-benchmark](https://github.com/mostafizurlamar-boop/temporal-fraud-detection-benchmark) |
| Payment and Procurement Drift Monitor | [payment-procurement-drift-monitor](https://github.com/mostafizurlamar-boop/payment-procurement-drift-monitor) |
| Procurement Anomaly and Relationship Explorer | [procurement-anomaly-relationship-explorer](https://github.com/mostafizurlamar-boop/procurement-anomaly-relationship-explorer) |
| Synthetic Healthcare Claims Test Generator | [synthetic-healthcare-claims-generator](https://github.com/mostafizurlamar-boop/synthetic-healthcare-claims-generator) |
| Pilot Evaluation and Reviewer Report Kit | [pilot-evaluation-report-kit](https://github.com/mostafizurlamar-boop/pilot-evaluation-report-kit) |

## What it does

1. Reads a transaction file with dates, amounts, vendor IDs and, where available, known labels.
2. Trains a baseline model (logistic regression on backward-looking features) on the older transactions.
3. Evaluates it on each later month or quarter, in order.
4. Compares three approaches: the model trained once, the same model retrained as new labels arrive, and a no-model reference that ranks by amount.
5. Reports how many alerts a reviewer would need to examine in each period, with precision and recall wherever enough labels exist to compute them.
6. Converts alerts into reviewer workload: review hours, periods over capacity, and how far down the ranked list a reviewer must go to reach 50% and 80% of known positives.
7. Writes a report that can be regenerated from the same inputs. Output files carry no timestamps.

[Example report](examples/benchmark_report/report.md)

## Install

Python 3.10 or later.

```
git clone https://github.com/mostafizurlamar-boop/temporal-fraud-detection-benchmark.git
cd temporal-fraud-detection-benchmark
python -m pip install -e .
```

## Quick start

```
tfdbench make-data --out out/data
tfdbench run --data out/data/synthetic_payments.csv --out out/benchmark --train-end 2024-01-01
```

The first command writes a synthetic payment file. The second writes `report.md`, three charts, `metrics_by_period.csv`, `scored_transactions.csv` and `results.json` to `out/benchmark`. The same outputs, produced by these commands, are in [examples](examples).

To use your own file, see [docs/data_format.md](docs/data_format.md).

## Documentation

- [How the benchmark works and how to read the report](docs/benchmark.md)
- [Data format](docs/data_format.md)
- [The synthetic dataset](docs/synthetic_data.md)

## Limits

- Results in this repository come from synthetic data in which the patterns were designed in. They show that the software runs and how the measures behave when patterns shift in a known way. They say nothing about any real institution's data.
- Precision and recall are reported only where enough outcome labels exist. Where they do not, the report shows alert counts and says that performance was not measured.
- One simple baseline is included. The benchmark provides the comparison over time; it does not identify the best model.

## Development

```
python -m pip install -e ".[dev]"
python -m pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Never include real payment, vendor, provider, patient or claims records in an issue, pull request, test or example.

## License

[MIT](LICENSE)
