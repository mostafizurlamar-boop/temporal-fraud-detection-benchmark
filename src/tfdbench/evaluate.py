"""Chronological evaluation of a baseline fraud-screening model.

The benchmark asks one question: if a model is built on older transactions,
how useful is it on the transactions that come afterwards?

Three approaches are compared on every later period:

``static``
    The baseline model is trained once, on labelled transactions dated before
    the training cut-off, and never updated.
``retrained``
    The same model is refitted before each period on all labelled transactions
    old enough for their outcome to be known.
``amount_rank``
    No model: transactions are ranked by amount, largest first. This is the
    reference a model has to beat.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from tfdbench import metrics as m
from tfdbench.features import FEATURE_COLUMNS, build_features
from tfdbench.io import Columns

STRATEGIES = {
    "static": "Trained once",
    "retrained": "Retrained each period",
    "amount_rank": "Largest amounts first (no model)",
}


@dataclass
class BenchmarkConfig:
    """Settings for one benchmark run."""

    train_end: str | None = None
    """Transactions dated before this day are the initial training window.
    Defaults to the start of the middle period in the file."""
    period: str = "M"
    """Evaluation period: ``M`` for months or ``Q`` for quarters."""
    alert_rate: float = 0.02
    """Share of training-window transactions that the alert threshold flags."""
    review_capacity: int = 25
    """Number of alerts a reviewer can examine per period."""
    label_delay_periods: int = 1
    """Periods that pass before a transaction's outcome is known and can be
    used for retraining."""
    min_label_coverage: float = 0.8
    """Precision and recall are reported for a period only if at least this
    share of its transactions has a known label."""
    minutes_per_alert: float = 20.0
    """Assumed reviewer time per alert, used only to convert alert counts into
    hours. Replace it with a figure from your own review records."""
    seed: int = 0


@dataclass
class BenchmarkResult:
    config: BenchmarkConfig
    data_info: dict
    metrics: pd.DataFrame
    scored: pd.DataFrame
    summary: dict
    coefficients: pd.DataFrame
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "config": asdict(self.config),
            "data": self.data_info,
            "summary": self.summary,
            "notes": self.notes,
            "metrics_by_period": self.metrics.to_dict(orient="records"),
            "static_model_coefficients": self.coefficients.to_dict(orient="records"),
        }


def make_baseline_model(seed: int = 0) -> Pipeline:
    """Logistic regression on standardised features, weighted for class imbalance."""
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed),
    )


def _fit(features: pd.DataFrame, labels: np.ndarray, rows: np.ndarray, seed: int) -> Pipeline:
    usable = rows & ~np.isnan(labels)
    y = labels[usable]
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError(
            "The training window needs labelled examples of both classes "
            f"(found {int(y.sum())} positive and {int(len(y) - y.sum())} negative). "
            "Choose a later --train-end or check the label column."
        )
    return make_baseline_model(seed).fit(features.loc[usable].to_numpy(), y.astype(int))


def _period_row(scores: np.ndarray, labels: np.ndarray, threshold: float, config: BenchmarkConfig) -> dict:
    known = ~np.isnan(labels)
    coverage = float(known.mean()) if len(labels) else float("nan")
    row = {
        "n_transactions": int(len(labels)),
        "n_labeled": int(known.sum()),
        "label_coverage": coverage,
        "n_positive": int((labels == 1).sum()),
        "labels_reliable": bool(coverage >= config.min_label_coverage and (labels == 1).sum() > 0),
        "threshold": float(threshold),
    }
    row.update(m.threshold_metrics(scores, labels, threshold))
    row.update(m.top_k_metrics(scores, labels, config.review_capacity))
    row["average_precision"] = m.average_precision(scores, labels)
    row.update(m.workload_metrics(scores, labels, threshold, config.review_capacity, config.minutes_per_alert))
    if not row["labels_reliable"]:
        for name in m.LABEL_BASED:
            row[name] = float("nan")
    return row


def _pooled(rows: pd.DataFrame) -> dict:
    reliable = rows[rows["labels_reliable"]]
    out = {
        "periods_evaluated": int(len(rows)),
        "periods_with_reliable_labels": int(len(reliable)),
        "total_alerts": int(rows["n_alerts"].sum()),
        "mean_alerts_per_period": float(rows["n_alerts"].mean()),
        "total_review_hours": float(rows["review_hours"].sum()),
        "periods_over_capacity": int((rows["alerts_over_capacity"] > 0).sum()),
    }
    if len(reliable):
        first, last = reliable.iloc[0], reliable.iloc[-1]
        positives = reliable["n_positive"].sum()
        out.update(
            {
                "pooled_precision": m.ratio(
                    reliable["alert_true_positives"].sum(), reliable["alerts_with_known_outcome"].sum()
                ),
                "pooled_recall": m.ratio(reliable["alert_true_positives"].sum(), positives),
                "pooled_recall_at_k": m.ratio(reliable["top_k_true_positives"].sum(), positives),
                "pooled_alerts_per_true_positive": m.ratio(
                    reliable["alerts_with_known_outcome"].sum(), reliable["alert_true_positives"].sum()
                ),
                "first_period": str(first["period"]),
                "last_period": str(last["period"]),
                "first_period_precision": float(first["precision"]),
                "last_period_precision": float(last["precision"]),
                "first_period_recall": float(first["recall"]),
                "last_period_recall": float(last["recall"]),
                "mean_average_precision": float(reliable["average_precision"].mean()),
                "first_period_average_precision": float(first["average_precision"]),
                "last_period_average_precision": float(last["average_precision"]),
                "first_period_alerts": int(first["n_alerts"]),
                "last_period_alerts": int(last["n_alerts"]),
            }
        )
    return out


def run_benchmark(
    df: pd.DataFrame, config: BenchmarkConfig | None = None, columns: Columns | None = None
) -> BenchmarkResult:
    """Run the chronological benchmark on a transaction table.

    ``df`` must be in chronological order with a label column, as returned by
    ``load_transactions(path, require_label=True)``.
    """
    config = config or BenchmarkConfig()
    columns = columns or Columns()
    if config.period not in ("M", "Q"):
        raise ValueError("period must be 'M' (month) or 'Q' (quarter)")
    if not 0 < config.alert_rate < 1:
        raise ValueError("alert_rate must be between 0 and 1")
    if config.review_capacity < 1:
        raise ValueError("review_capacity must be at least 1")
    if config.minutes_per_alert <= 0:
        raise ValueError("minutes_per_alert must be greater than 0")

    dates = pd.to_datetime(df[columns.date])
    labels = df[columns.label].to_numpy(dtype=float)
    amounts = df[columns.amount].to_numpy(dtype=float)
    periods = dates.dt.to_period(config.period)
    all_periods = sorted(periods.unique())
    if len(all_periods) < 3:
        raise ValueError("The file must cover at least three periods to run a chronological benchmark.")

    if config.train_end is None:
        train_end = all_periods[len(all_periods) // 2].start_time
    else:
        train_end = pd.Timestamp(config.train_end)
    eval_periods = [p for p in all_periods if p.start_time >= train_end]
    if not eval_periods:
        raise ValueError(f"No complete evaluation period starts on or after the training cut-off {train_end.date()}.")
    in_initial_window = (dates < train_end).to_numpy()
    if not in_initial_window.any():
        raise ValueError(f"No transactions are dated before the training cut-off {train_end.date()}.")

    features = build_features(df, columns)
    x_all = features.to_numpy()
    notes: list[str] = []

    static_model = _fit(features, labels, in_initial_window, config.seed)
    static_scores = static_model.predict_proba(x_all)[:, 1]
    static_threshold = float(np.quantile(static_scores[in_initial_window], 1 - config.alert_rate))
    amount_threshold = float(np.quantile(amounts[in_initial_window], 1 - config.alert_rate))

    train_positives = int((labels[in_initial_window] == 1).sum())
    if train_positives < 30:
        notes.append(
            f"The initial training window holds only {train_positives} known positives. "
            "Results from so few examples are unstable."
        )

    rows: list[dict] = []
    initial_alert = (static_scores[in_initial_window] >= static_threshold).astype(int)
    scored_parts: list[pd.DataFrame] = [
        pd.DataFrame(
            {
                columns.transaction_id: df.loc[in_initial_window, columns.transaction_id].to_numpy(),
                columns.date: dates[in_initial_window].dt.strftime("%Y-%m-%d").to_numpy(),
                "period": periods[in_initial_window].astype(str).to_numpy(),
                "window": "training",
                columns.label: labels[in_initial_window],
                "score_static": np.round(static_scores[in_initial_window], 6),
                "alert_static": initial_alert,
                "score_retrained": np.round(static_scores[in_initial_window], 6),
                "alert_retrained": initial_alert,
            }
        )
    ]
    for period in eval_periods:
        in_period = (periods == period).to_numpy()
        y = labels[in_period]

        cutoff = max(train_end, (period - config.label_delay_periods).start_time)
        in_window = (dates < cutoff).to_numpy()
        if cutoff == train_end:
            retrained_scores_all, retrained_threshold = static_scores, static_threshold
        else:
            model = _fit(features, labels, in_window, config.seed)
            retrained_scores_all = model.predict_proba(x_all)[:, 1]
            retrained_threshold = float(np.quantile(retrained_scores_all[in_window], 1 - config.alert_rate))

        per_strategy = {
            "static": (static_scores[in_period], static_threshold, train_end, in_initial_window),
            "retrained": (retrained_scores_all[in_period], retrained_threshold, cutoff, in_window),
            "amount_rank": (amounts[in_period], amount_threshold, train_end, in_initial_window),
        }
        part = pd.DataFrame(
            {
                columns.transaction_id: df.loc[in_period, columns.transaction_id].to_numpy(),
                columns.date: dates[in_period].dt.strftime("%Y-%m-%d").to_numpy(),
                "period": str(period),
                "window": "evaluation",
                columns.label: y,
            }
        )
        for strategy, (scores, threshold, strategy_cutoff, window) in per_strategy.items():
            row = {"strategy": strategy, "period": str(period)}
            row.update(_period_row(scores, y, threshold, config))
            row["train_cutoff"] = str(pd.Timestamp(strategy_cutoff).date())
            row["n_train_labeled"] = int((window & ~np.isnan(labels)).sum())
            rows.append(row)
            if strategy != "amount_rank":
                part[f"score_{strategy}"] = np.round(scores, 6)
                part[f"alert_{strategy}"] = (scores >= threshold).astype(int)
        scored_parts.append(part)

    metrics = pd.DataFrame(rows)
    summary = {name: _pooled(metrics[metrics["strategy"] == name]) for name in STRATEGIES}

    withheld = metrics[(metrics["strategy"] == "static") & ~metrics["labels_reliable"]]["period"].tolist()
    if withheld:
        notes.append(
            "Precision and recall are withheld for "
            + ", ".join(withheld)
            + f" because fewer than {config.min_label_coverage:.0%} of transactions in the period have a "
            "known label, or no known positives are present. Alert counts are still reported."
        )

    logistic = static_model.named_steps["logisticregression"]
    coefficients = (
        pd.DataFrame({"feature": FEATURE_COLUMNS, "coefficient": logistic.coef_[0]})
        .sort_values("coefficient", key=np.abs, ascending=False)
        .reset_index(drop=True)
    )

    known = ~np.isnan(labels)
    data_info = {
        "n_transactions": int(len(df)),
        "first_date": str(dates.min().date()),
        "last_date": str(dates.max().date()),
        "n_vendors": int(df[columns.vendor].nunique()),
        "n_labeled": int(known.sum()),
        "label_coverage": float(known.mean()),
        "n_positive": int((labels == 1).sum()),
        "positive_rate_among_labeled": m.ratio((labels == 1).sum(), known.sum()),
        "train_end": str(train_end.date()),
        "n_train_transactions": int(in_initial_window.sum()),
        "n_train_labeled": int((in_initial_window & known).sum()),
        "n_train_positive": train_positives,
        "evaluation_periods": [str(p) for p in eval_periods],
    }
    return BenchmarkResult(
        config=config,
        data_info=data_info,
        metrics=metrics,
        scored=pd.concat(scored_parts, ignore_index=True),
        summary=summary,
        coefficients=coefficients,
        notes=notes,
    )
