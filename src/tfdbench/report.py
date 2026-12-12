"""Write the benchmark outputs: a Markdown report, charts, and data files.

Nothing written here contains a timestamp. Running the benchmark twice on the
same file with the same settings and library versions produces identical
output files, so a report can be checked by regenerating it.
"""

from __future__ import annotations

import json
import math
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

import tfdbench
from tfdbench.evaluate import STRATEGIES, BenchmarkResult
from tfdbench.charts import line_chart_svg
from tfdbench.features import FEATURE_DESCRIPTIONS

LF = {"lineterminator": "\n"}


def pct(value: float, digits: int = 1) -> str:
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}%}"


def table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def environment() -> dict:
    return {
        "temporal-fraud-detection-benchmark": tfdbench.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__,
    }


def clean_json(value):
    """Convert NaN to null and NumPy scalars to plain Python for JSON output."""
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _command(result: BenchmarkResult, data_path: str, out_dir: str) -> str:
    c = result.config
    return (
        f"tfdbench run --data {data_path} --out {out_dir} --train-end {result.data_info['train_end']} "
        f"--period {c.period} --alert-rate {c.alert_rate} --review-capacity {c.review_capacity} "
        f"--label-delay {c.label_delay_periods} --min-label-coverage {c.min_label_coverage} "
        f"--minutes-per-alert {c.minutes_per_alert:g} --seed {c.seed}"
    )


def _headline(result: BenchmarkResult) -> list[str]:
    lines = []
    for name in ("static", "retrained"):
        s = result.summary[name]
        if "first_period" not in s:
            continue
        lines.append(
            f"- **{STRATEGIES[name]}:** recall at the fixed threshold was {pct(s['first_period_recall'])} in "
            f"{s['first_period']} and {pct(s['last_period_recall'])} in {s['last_period']}; precision was "
            f"{pct(s['first_period_precision'])} and {pct(s['last_period_precision'])}. The threshold raised "
            f"{s['first_period_alerts']} alerts in {s['first_period']} and {s['last_period_alerts']} in "
            f"{s['last_period']}. Average precision was {s['first_period_average_precision']:.3f} and "
            f"{s['last_period_average_precision']:.3f} (mean over labelled periods {s['mean_average_precision']:.3f})."
        )
    return lines


def render_report(result: BenchmarkResult, data_path: str, data_sha256: str, out_dir: str) -> str:
    c, d = result.config, result.data_info
    unit = "month" if c.period == "M" else "quarter"
    metrics = result.metrics
    periods = d["evaluation_periods"]

    def by_strategy(name: str) -> pd.DataFrame:
        return metrics[metrics["strategy"] == name].set_index("period").loc[periods]

    out: list[str] = [
        "# Temporal Fraud Detection Benchmark: results report",
        "",
        "> This report measures how a screening model built on older transactions performs on later "
        "transactions. The alerts it counts are screening leads for human review. They are not findings "
        "of fraud, and the results describe only the data file named below.",
        "",
        "## Summary",
        "",
        f"- **Data:** {d['n_transactions']:,} transactions to {d['n_vendors']:,} vendors, dated "
        f"{d['first_date']} to {d['last_date']}. {pct(d['label_coverage'])} have a known label; "
        f"{d['n_positive']:,} are known positives ({pct(d['positive_rate_among_labeled'])} of labelled "
        "transactions).",
        f"- **Design:** the baseline model was trained on the {d['n_train_labeled']:,} labelled transactions "
        f"dated before {d['train_end']} ({d['n_train_positive']:,} known positives) and evaluated on "
        f"{len(periods)} later {unit}s, {periods[0]} to {periods[-1]}.",
    ]
    out += _headline(result)
    out += [f"- **Note:** {note}" for note in result.notes]
    out += [
        "",
        "## What was compared",
        "",
        table(
            ["Approach", "Description"],
            [
                [
                    STRATEGIES["static"],
                    f"Logistic regression fitted once on labelled transactions before {d['train_end']}, then left unchanged.",
                ],
                [
                    STRATEGIES["retrained"],
                    f"The same model refitted before each {unit} on all labelled transactions at least "
                    f"{c.label_delay_periods} {unit}(s) old, allowing time for outcomes to become known.",
                ],
                [
                    STRATEGIES["amount_rank"],
                    "Transactions ranked by amount. A reference point: a model should do better than this.",
                ],
            ],
        ),
        "",
        "Two ways of turning scores into a reviewer's workload are reported:",
        "",
        f"- **Fixed threshold.** The alert threshold is set so that {pct(c.alert_rate)} of training-window "
        "transactions are flagged, and is then held fixed. The number of alerts in later periods is free "
        "to rise or fall as transaction patterns change.",
        f"- **Fixed capacity.** A reviewer examines the {c.review_capacity} highest-scoring transactions "
        f"each {unit}, whatever their scores.",
        "",
        "## Recall over time",
        "",
        "Share of known positives that received an alert at the fixed threshold.",
        "",
        "![Recall at the fixed threshold by period](recall_by_period.svg)",
        "",
        table(
            ["Period", "Known positives"] + [STRATEGIES[s] for s in STRATEGIES],
            [
                [p, int(by_strategy("static").loc[p, "n_positive"])]
                + [pct(by_strategy(s).loc[p, "recall"]) for s in STRATEGIES]
                for p in periods
            ],
        ),
        "",
        "## Ranking quality over time",
        "",
        "Average precision summarises how well each approach ranks known positives above other "
        "transactions, across every possible threshold (1.0 is a perfect ranking). It does not depend on "
        "the alert threshold or on review capacity.",
        "",
        "![Average precision by period](average_precision_by_period.svg)",
        "",
        table(
            ["Period"] + [STRATEGIES[s] for s in STRATEGIES],
            [
                [p]
                + [
                    "n/a" if math.isnan(v) else f"{v:.3f}"
                    for v in (by_strategy(s).loc[p, "average_precision"] for s in STRATEGIES)
                ]
                for p in periods
            ],
        ),
        "",
        "## Alerts a reviewer would need to examine",
        "",
        "Number of transactions at or above the fixed threshold in each period.",
        "",
        "![Alerts at the fixed threshold by period](alerts_by_period.svg)",
        "",
        table(
            ["Period", "Transactions"] + [STRATEGIES[s] for s in STRATEGIES],
            [
                [p, f"{int(by_strategy('static').loc[p, 'n_transactions']):,}"]
                + [int(by_strategy(s).loc[p, "n_alerts"]) for s in STRATEGIES]
                for p in periods
            ],
        ),
        "",
    ]

    def count(value: float) -> str:
        return "n/a" if math.isnan(value) else f"{value:,.0f}"

    out += [
        "## Reviewer workload",
        "",
        f"Review capacity is set at {c.review_capacity} alerts per {unit}, and each alert is assumed to take "
        f"{c.minutes_per_alert:g} minutes to review. Both figures are inputs to this run, not measurements. "
        "Replace them with figures from your own review records.",
        "",
    ]
    for name in ("static", "retrained"):
        rows = by_strategy(name)
        s = result.summary[name]
        out += [
            f"**{STRATEGIES[name]}**",
            "",
            table(
                [
                    "Period",
                    "Alerts",
                    "Review hours",
                    "Alerts over capacity",
                    "Alerts reviewed per known positive found",
                    "Alerts needed to reach 50% recall",
                    "Alerts needed to reach 80% recall",
                ],
                [
                    [
                        p,
                        int(r["n_alerts"]),
                        f"{r['review_hours']:.1f}",
                        int(r["alerts_over_capacity"]),
                        "n/a" if math.isnan(r["alerts_per_true_positive"]) else f"{r['alerts_per_true_positive']:.1f}",
                        count(r["alerts_for_recall_50"]),
                        count(r["alerts_for_recall_80"]),
                    ]
                    for p, r in rows.iterrows()
                ],
            ),
            "",
            f"Total review time across {s['periods_evaluated']} periods: {s['total_review_hours']:.1f} hours. "
            f"Alerts exceeded capacity in {s['periods_over_capacity']} of {s['periods_evaluated']} periods.",
            "",
        ]
    out += [
        "The last two columns do not depend on the threshold. They give the number of transactions a "
        "reviewer would have to work through, starting from the highest score, before reaching half or "
        "four-fifths of the period's known positives.",
        "",
    ]

    for name in STRATEGIES:
        rows = by_strategy(name)
        out += [
            f"## Detail: {STRATEGIES[name].lower()}",
            "",
            table(
                [
                    "Period",
                    "Transactions",
                    "Label coverage",
                    "Known positives",
                    "Alerts",
                    "Precision",
                    "Recall",
                    f"Precision in top {c.review_capacity}",
                    f"Recall in top {c.review_capacity}",
                    "Average precision",
                ],
                [
                    [
                        p,
                        f"{int(r['n_transactions']):,}",
                        pct(r["label_coverage"]),
                        int(r["n_positive"]),
                        int(r["n_alerts"]),
                        pct(r["precision"]),
                        pct(r["recall"]),
                        pct(r["precision_at_k"]),
                        pct(r["recall_at_k"]),
                        "n/a" if math.isnan(r["average_precision"]) else f"{r['average_precision']:.3f}",
                    ]
                    for p, r in rows.iterrows()
                ],
            ),
            "",
        ]
        s = result.summary[name]
        if "pooled_recall" in s:
            out += [
                f"Across the {s['periods_with_reliable_labels']} periods with reliable labels: precision "
                f"{pct(s['pooled_precision'])}, recall {pct(s['pooled_recall'])}, recall within the top "
                f"{c.review_capacity} per period {pct(s['pooled_recall_at_k'])}. Mean alerts per period across "
                f"all {s['periods_evaluated']} periods: {s['mean_alerts_per_period']:.1f}.",
                "",
            ]

    out += [
        "## Baseline model",
        "",
        "Logistic regression on standardised features, with classes weighted to offset imbalance. "
        "Coefficients below are for the model trained once; a larger absolute value means the feature "
        "moves the score more.",
        "",
        table(
            ["Feature", "Coefficient", "Meaning"],
            [
                [f"`{r.feature}`", f"{r.coefficient:+.3f}", FEATURE_DESCRIPTIONS[r.feature]]
                for r in result.coefficients.itertuples()
            ],
        ),
        "",
        "## How to read these results",
        "",
        "- **Precision** is the share of alerts with a known outcome that were known positives. "
        "**Recall** is the share of known positives that received an alert.",
        "- Precision and recall are computed only from transactions whose outcome is known. Where few "
        "outcomes are known the measures are withheld and shown as n/a.",
        "- Labels record what has been confirmed so far. Improper payments that were never detected are "
        "recorded as negatives, so true recall is lower than measured recall by an unknown amount.",
        "- Each period holds a small number of known positives. Differences of a few percentage points "
        "between periods or approaches are within the range of chance.",
        "- A fall in recall for the model trained once shows that it fits later transactions less well. "
        "It does not by itself show why.",
        "- Retraining assumes that outcomes become known within the stated delay. Where review takes "
        "longer, the benefit of retraining will be smaller than shown.",
        "- Results on one data file do not establish how the model would perform on another "
        "organisation's payments.",
        "",
        "## Reproducing this report",
        "",
        "```",
        _command(result, data_path, out_dir),
        "```",
        "",
        table(["Input", "Value"], [["Data file", f"`{data_path}`"], ["SHA-256", f"`{data_sha256}`"]]),
        "",
        table(["Software", "Version"], [[k, v] for k, v in environment().items()]),
        "",
        "Files written alongside this report: `metrics_by_period.csv` (every number in the tables above), "
        "`scored_transactions.csv` (scores and alert flags for each transaction in the training and evaluation windows), `results.json` "
        "(settings, summary and metrics in machine-readable form), and the three charts. The report contains "
        "no timestamp, so a repeat run with the same inputs and library versions produces identical files.",
        "",
    ]
    return "\n".join(out)


def write_outputs(result: BenchmarkResult, out_dir: str | Path, data_path: str, data_sha256: str) -> dict[str, Path]:
    """Write the report, charts and data files for a benchmark run."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    out_label = Path(out_dir).as_posix()
    data_label = Path(data_path).as_posix()
    periods = result.data_info["evaluation_periods"]
    metrics = result.metrics

    def series(column: str) -> dict[str, list]:
        return {
            STRATEGIES[name]: metrics[metrics["strategy"] == name].set_index("period").loc[periods, column].tolist()
            for name in STRATEGIES
        }

    paths = {
        "report": out / "report.md",
        "metrics": out / "metrics_by_period.csv",
        "scored": out / "scored_transactions.csv",
        "json": out / "results.json",
        "recall_chart": out / "recall_by_period.svg",
        "ap_chart": out / "average_precision_by_period.svg",
        "alerts_chart": out / "alerts_by_period.svg",
    }
    paths["report"].write_text(render_report(result, data_label, data_sha256, out_label), encoding="utf-8", newline="\n")
    metrics.to_csv(paths["metrics"], index=False, float_format="%.6f", **LF)
    result.scored.to_csv(paths["scored"], index=False, **LF)
    payload = result.to_dict()
    payload["data"]["file"] = data_label
    payload["data"]["sha256"] = data_sha256
    payload["environment"] = environment()
    paths["json"].write_text(json.dumps(clean_json(payload), indent=2) + "\n", encoding="utf-8", newline="\n")
    paths["recall_chart"].write_text(
        line_chart_svg(periods, series("recall"), "Recall at the fixed threshold", "Share of known positives alerted", scale="percent"),
        encoding="utf-8",
        newline="\n",
    )
    paths["ap_chart"].write_text(
        line_chart_svg(periods, series("average_precision"), "Average precision by period", "Average precision (1.0 = perfect ranking)", scale="unit"),
        encoding="utf-8",
        newline="\n",
    )
    paths["alerts_chart"].write_text(
        line_chart_svg(periods, series("n_alerts"), "Alerts at the fixed threshold", "Alerts per period"),
        encoding="utf-8",
        newline="\n",
    )
    return paths
