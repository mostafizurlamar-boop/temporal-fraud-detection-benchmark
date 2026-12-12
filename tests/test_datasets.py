import pandas as pd

from tfdbench.datasets import generate_payments
from tfdbench.datasets.payments import SCENARIO_BURST, SCENARIO_DUPLICATE, SCENARIO_SPLIT


def test_same_seed_gives_same_data():
    a = generate_payments(seed=11, n_months=8, n_vendors=60)
    b = generate_payments(seed=11, n_months=8, n_vendors=60)
    pd.testing.assert_frame_equal(a.transactions, b.transactions)
    pd.testing.assert_frame_equal(a.vendors, b.vendors)
    pd.testing.assert_frame_equal(a.key, b.key)


def test_different_seed_gives_different_data():
    a = generate_payments(seed=11, n_months=8, n_vendors=60)
    b = generate_payments(seed=12, n_months=8, n_vendors=60)
    assert not a.transactions["amount"].reset_index(drop=True).equals(b.transactions["amount"].reset_index(drop=True))


def test_structure(small_payments):
    tx, key, vendors = small_payments.transactions, small_payments.key, small_payments.vendors
    assert tx["transaction_id"].is_unique
    assert tx["date"].is_monotonic_increasing
    assert (tx["amount"] > 0).all()
    assert set(tx["vendor_id"]) == set(vendors["vendor_id"])
    assert list(key["transaction_id"]) == list(tx["transaction_id"])


def test_labels_blank_only_in_final_month(small_payments):
    tx = small_payments.transactions
    last_month = tx["date"].dt.to_period("M").max()
    in_tail = tx["date"].dt.to_period("M") == last_month
    assert tx.loc[in_tail, "label"].isna().all()
    assert tx.loc[~in_tail, "label"].notna().all()


def test_labels_match_key_where_known(small_payments):
    tx, key = small_payments.transactions, small_payments.key
    known = tx["label"].notna()
    assert (tx.loc[known, "label"].astype(int) == key.loc[known, "true_label"]).all()


def test_scenarios_have_the_intended_shape(small_payments):
    tx = small_payments.transactions.merge(small_payments.key, on="transaction_id")
    assert {SCENARIO_DUPLICATE, SCENARIO_SPLIT, SCENARIO_BURST} <= set(tx["scenario"])

    split = tx[tx["scenario"] == SCENARIO_SPLIT]
    assert split["amount"].between(9_000, 9_950).all()

    burst = tx[tx["scenario"] == SCENARIO_BURST]
    assert (burst["amount"] % 500 == 0).all()

    # Every duplicate shares vendor and amount with an earlier payment.
    duplicate = tx[tx["scenario"] == SCENARIO_DUPLICATE]
    for row in duplicate.itertuples():
        earlier = tx[(tx["vendor_id"] == row.vendor_id) & (tx["amount"] == row.amount) & (tx["date"] < row.date)]
        assert len(earlier) >= 1
