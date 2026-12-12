import filecmp
import json
import math

import numpy as np
import pandas as pd
import pytest

from tfdbench import BenchmarkConfig, run_benchmark, write_outputs
from tfdbench import metrics as m
from tfdbench.cli import main
from tfdbench.io import load_transactions

NAN = float("nan")


def test_threshold_metrics_hand_checked():
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    labels = np.array([1.0, 0.0, NAN, 1.0, 0.0])
    out = m.threshold_metrics(scores, labels, threshold=0.7)
    assert out["n_alerts"] == 3  # the unlabelled transaction still needs review
    assert out["alerts_with_known_outcome"] == 2
    assert out["alert_true_positives"] == 1
    assert out["precision"] == 0.5
    assert out["recall"] == 0.5


def test_top_k_metrics_hand_checked():
    scores = np.array([0.1, 0.9, 0.8, 0.7, 0.2])
    labels = np.array([1.0, 1.0, 0.0, 1.0, 0.0])
    out = m.top_k_metrics(scores, labels, k=2)
    assert out["top_k_true_positives"] == 1
    assert out["precision_at_k"] == 0.5
    assert math.isclose(out["recall_at_k"], 1 / 3)
    assert m.top_k_metrics(scores, labels, k=50)["top_k"] == 5


def test_alerts_needed_for_recall_hand_checked():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    labels = np.array([0.0, 1.0, NAN, 1.0, 0.0, 1.0])
    assert m.alerts_needed_for_recall(scores, labels, 0.5) == 4  # two of three positives
    assert m.alerts_needed_for_recall(scores, labels, 0.8) == 6
    assert m.alerts_needed_for_recall(scores, labels, 1 / 3) == 2
    assert math.isnan(m.alerts_needed_for_recall(scores, np.zeros(6), 0.5))


def test_workload_metrics_hand_checked():
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    labels = np.array([1.0, 0.0, NAN, 1.0, 0.0])
    out = m.workload_metrics(scores, labels, threshold=0.7, capacity=2, minutes_per_alert=30)
    assert out["review_hours"] == 1.5
    assert out["alerts_over_capacity"] == 1
    assert out["alerts_per_true_positive"] == 2.0


def test_metrics_undefined_without_known_outcomes():
    scores = np.array([0.9, 0.1])
    labels = np.array([NAN, NAN])
    assert math.isnan(m.threshold_metrics(scores, labels, 0.5)["precision"])
    assert math.isnan(m.threshold_metrics(scores, labels, 0.5)["recall"])
    assert math.isnan(m.average_precision(scores, labels))


@pytest.fixture(scope="module")
def result(small_transactions):
    return run_benchmark(small_transactions, BenchmarkConfig(train_end="2023-07-01", review_capacity=10))


def test_evaluation_is_chronological(result, small_transactions):
    assert result.data_info["evaluation_periods"] == [f"2023-{month:02d}" for month in range(7, 13)]
    scored = result.scored
    assert pd.to_datetime(scored.loc[scored["window"] == "evaluation", "date"]).min() >= pd.Timestamp("2023-07-01")
    assert pd.to_datetime(scored.loc[scored["window"] == "training", "date"]).max() < pd.Timestamp("2023-07-01")
    assert len(scored) == len(small_transactions)
    assert result.data_info["n_train_transactions"] == int((small_transactions["date"] < "2023-07-01").sum())


def test_retraining_never_uses_data_from_the_period_it_scores(result):
    rows = result.metrics[result.metrics["strategy"] == "retrained"]
    for row in rows.itertuples():
        assert pd.Timestamp(row.train_cutoff) <= pd.Period(row.period).start_time


def test_first_period_matches_static_model(result):
    first = result.metrics[result.metrics["period"] == "2023-07"].set_index("strategy")
    for column in ["n_alerts", "alert_true_positives", "top_k_true_positives"]:
        assert first.loc["static", column] == first.loc["retrained", column]


def test_label_based_metrics_withheld_when_labels_missing(result):
    last = result.metrics[result.metrics["period"] == "2023-12"]
    assert not last["labels_reliable"].any()
    assert last[m.LABEL_BASED].isna().all().all()
    assert (last["n_alerts"] >= 0).all()
    assert any("2023-12" in note for note in result.notes)


def test_metrics_are_consistent(result):
    reliable = result.metrics[result.metrics["labels_reliable"]]
    assert (reliable["alert_true_positives"] <= reliable["n_alerts"]).all()
    assert (reliable["alert_true_positives"] <= reliable["n_positive"]).all()
    assert reliable["precision"].dropna().between(0, 1).all()
    assert reliable["recall"].between(0, 1).all()
    assert (reliable["top_k"] == 10).all()


def test_model_ranks_better_than_amount_alone(result):
    assert result.summary["static"]["mean_average_precision"] > result.summary["amount_rank"]["mean_average_precision"]


def test_training_window_must_contain_both_classes(small_transactions):
    only_negatives = small_transactions.copy()
    only_negatives["label"] = 0.0
    with pytest.raises(ValueError, match="both classes"):
        run_benchmark(only_negatives, BenchmarkConfig(train_end="2023-07-01"))


def test_cli_run_is_reproducible(small_payments_dir, tmp_path):
    data = str(small_payments_dir / "synthetic_payments.csv")
    outputs = []
    for name in ("first", "second"):
        out = tmp_path / name
        assert main(["run", "--data", data, "--out", str(out), "--train-end", "2023-07-01"]) == 0
        outputs.append(out)

    names = sorted(p.name for p in outputs[0].iterdir())
    assert names == [
        "alerts_by_period.svg",
        "average_precision_by_period.svg",
        "metrics_by_period.csv",
        "recall_by_period.svg",
        "report.md",
        "results.json",
        "scored_transactions.csv",
    ]
    for name in names:
        if name in ("report.md", "results.json"):
            continue  # these two quote the output directory, which differs between the runs
        assert filecmp.cmp(outputs[0] / name, outputs[1] / name, shallow=False), name

    results = json.loads((outputs[0] / "results.json").read_text(encoding="utf-8"))
    assert len(results["data"]["sha256"]) == 64
    report = (outputs[0] / "report.md").read_text(encoding="utf-8")
    assert "not findings of fraud" in report
    assert results["data"]["sha256"] in report


def test_cli_reports_missing_columns(tmp_path, capsys):
    path = tmp_path / "bad.csv"
    path.write_text("transaction_id,date,amount\n1,2024-01-01,5\n", encoding="utf-8")
    assert main(["run", "--data", str(path), "--out", str(tmp_path / "out")]) == 2
    assert "missing required column" in capsys.readouterr().err


def test_loader_rejects_unexpected_label_values(tmp_path):
    path = tmp_path / "bad_label.csv"
    path.write_text("transaction_id,date,amount,vendor_id,label\n1,2024-01-01,5,V1,maybe\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be 1, 0 or blank"):
        load_transactions(path)
