"""Transaction features for the baseline model.

Every feature is backward-looking: the value for a transaction uses only that
transaction and earlier transactions to the same vendor. Nothing from the
future, and no label information, enters a feature. This matters for a
chronological benchmark, where the purpose is to imitate scoring a payment at
the time it is made.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tfdbench.io import Columns

FEATURE_COLUMNS = [
    "amount_log",
    "amount_vs_vendor_median",
    "vendor_first_payment",
    "vendor_prior_payments_log",
    "vendor_age_days_log",
    "days_since_prev_payment",
    "vendor_payments_prev_7d",
    "vendor_payments_prev_30d",
    "repeat_amount_30d",
    "is_round_amount",
    "is_weekend",
    "is_month_end",
]

FEATURE_DESCRIPTIONS = {
    "amount_log": "Natural log of the payment amount.",
    "amount_vs_vendor_median": "Log amount minus the median log amount of the vendor's earlier payments.",
    "vendor_first_payment": "1 if this is the first payment to the vendor in the file.",
    "vendor_prior_payments_log": "Log of the number of earlier payments to the vendor.",
    "vendor_age_days_log": "Log of the days since the vendor's first payment in the file.",
    "days_since_prev_payment": "Days since the previous payment to the vendor (capped at 365).",
    "vendor_payments_prev_7d": "Earlier payments to the vendor in the preceding 7 days.",
    "vendor_payments_prev_30d": "Earlier payments to the vendor in the preceding 30 days.",
    "repeat_amount_30d": "1 if the same vendor was paid the same amount in the preceding 30 days.",
    "is_round_amount": "1 if the amount is a whole multiple of 100.",
    "is_weekend": "1 if the payment date falls on a Saturday or Sunday.",
    "is_month_end": "1 if the payment date is within the last three days of the month.",
}


def _prior_counts(group_code: np.ndarray, day_number: np.ndarray, window_days: int) -> np.ndarray:
    """Earlier rows in the same group within ``window_days``.

    Rows must already be sorted by group and then by day. Earlier rows on the
    same day count as prior payments.
    """
    offset = 10_000
    span = int(day_number.max()) + 2 * offset
    key = group_code.astype(np.int64) * span + day_number.astype(np.int64) + offset
    left = np.searchsorted(key, key - window_days, side="left")
    return np.arange(len(key)) - left


def build_features(df: pd.DataFrame, columns: Columns | None = None) -> pd.DataFrame:
    """Return one row of features per transaction, aligned with ``df.index``.

    ``df`` must be in chronological order, as returned by
    :func:`tfdbench.io.load_transactions`.
    """
    columns = columns or Columns()
    work = pd.DataFrame(
        {
            "vendor": df[columns.vendor].to_numpy(),
            "date": pd.to_datetime(df[columns.date]).to_numpy(),
            "amount": df[columns.amount].to_numpy(dtype=float),
            "order": np.arange(len(df)),
        },
        index=df.index,
    )
    work = work.sort_values(["vendor", "date", "order"], kind="mergesort")
    by_vendor = work.groupby("vendor", sort=False)

    out = pd.DataFrame(index=work.index)
    amount_log = np.log1p(work["amount"].clip(lower=0.0))
    out["amount_log"] = amount_log

    prior_median = amount_log.groupby(work["vendor"], sort=False).transform(
        lambda s: s.expanding().median().shift(1)
    )
    out["amount_vs_vendor_median"] = (amount_log - prior_median).fillna(0.0)

    prior_payments = by_vendor.cumcount()
    out["vendor_first_payment"] = (prior_payments == 0).astype(float)
    out["vendor_prior_payments_log"] = np.log1p(prior_payments)

    age_days = (work["date"] - by_vendor["date"].transform("min")).dt.days
    out["vendor_age_days_log"] = np.log1p(age_days)
    out["days_since_prev_payment"] = by_vendor["date"].diff().dt.days.fillna(365.0).clip(upper=365.0)

    group_code = by_vendor.ngroup().to_numpy()
    day_number = ((work["date"] - work["date"].min()).dt.days).to_numpy()
    out["vendor_payments_prev_7d"] = _prior_counts(group_code, day_number, 7)
    out["vendor_payments_prev_30d"] = _prior_counts(group_code, day_number, 30)

    cents = (work["amount"] * 100).round().astype("int64")
    same_amount_gap = work.groupby(["vendor", cents], sort=False)["date"].diff().dt.days
    out["repeat_amount_30d"] = (same_amount_gap <= 30).astype(float)

    out["is_round_amount"] = ((cents % 10_000 == 0) & (cents > 0)).astype(float)
    out["is_weekend"] = (work["date"].dt.day_of_week >= 5).astype(float)
    out["is_month_end"] = ((work["date"].dt.days_in_month - work["date"].dt.day) <= 2).astype(float)

    return out.loc[df.index, FEATURE_COLUMNS].astype(float)
