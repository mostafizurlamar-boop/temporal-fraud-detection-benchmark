import numpy as np
import pandas as pd

from tfdbench.features import FEATURE_COLUMNS, build_features


def _frame(rows):
    df = pd.DataFrame(rows, columns=["transaction_id", "date", "vendor_id", "amount"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def test_hand_checked_values():
    df = _frame(
        [
            ("a", "2024-01-01", "V1", 100.00),
            ("b", "2024-01-03", "V1", 100.00),
            ("c", "2024-01-03", "V2", 250.50),
            ("d", "2024-01-06", "V1", 400.00),  # a Saturday
            ("e", "2024-03-30", "V1", 100.00),
        ]
    )
    f = build_features(df)
    assert list(f.columns) == FEATURE_COLUMNS
    assert list(f.index) == list(df.index)

    assert f["vendor_first_payment"].tolist() == [1, 0, 1, 0, 0]
    assert f["days_since_prev_payment"].tolist() == [365, 2, 365, 3, 84]
    assert f["vendor_payments_prev_7d"].tolist() == [0, 1, 0, 2, 0]
    assert f["vendor_payments_prev_30d"].tolist() == [0, 1, 0, 2, 0]
    assert f["repeat_amount_30d"].tolist() == [0, 1, 0, 0, 0]
    assert f["is_round_amount"].tolist() == [1, 1, 0, 1, 1]
    assert f["is_weekend"].tolist() == [0, 0, 0, 1, 1]
    assert f["is_month_end"].tolist() == [0, 0, 0, 0, 1]

    # Fourth row: 400 against a prior median of 100 for the same vendor.
    expected = np.log1p(400.0) - np.log1p(100.0)
    assert np.isclose(f.loc[3, "amount_vs_vendor_median"], expected)
    assert f.loc[0, "amount_vs_vendor_median"] == 0


def test_same_day_payments_count_as_prior():
    df = _frame(
        [
            ("a", "2024-05-01", "V1", 9_500.00),
            ("b", "2024-05-01", "V1", 9_600.00),
            ("c", "2024-05-01", "V1", 9_700.00),
        ]
    )
    assert build_features(df)["vendor_payments_prev_7d"].tolist() == [0, 1, 2]


def test_features_do_not_use_later_transactions(small_transactions):
    """Dropping later transactions must leave the features of earlier ones unchanged."""
    full = build_features(small_transactions)
    cut = len(small_transactions) // 2
    prefix = build_features(small_transactions.iloc[:cut])
    pd.testing.assert_frame_equal(full.iloc[:cut], prefix)


def test_features_ignore_labels(small_transactions):
    shuffled = small_transactions.copy()
    shuffled["label"] = 1.0 - shuffled["label"].fillna(0.0)
    pd.testing.assert_frame_equal(build_features(small_transactions), build_features(shuffled))
