"""Synthetic payment and procurement transactions.

The records produced here are entirely fictional. They exist so that the
tool can be demonstrated and tested without touching real payment data.

The generator deliberately builds in two kinds of change over time:

* Ordinary change that has nothing to do with wrongdoing: prices rise, a
  contract repricing lifts amounts in some categories, a new payment method is
  adopted, and the vendor base grows.
* A changing mix of labelled test scenarios. Early months are dominated by
  inflated amounts; later months add split payments just below an approval
  threshold and bursts of payments to newly registered vendors.

Because the change is designed in, results on this dataset show how the
tool behaves when patterns shift. They say nothing about how often such
shifts occur in real payment systems.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

APPROVAL_THRESHOLD = 10_000.00

# Category name -> typical (median) payment amount.
CATEGORIES: dict[str, float] = {
    "office_supplies": 450.0,
    "travel": 700.0,
    "medical_supplies": 1_500.0,
    "facilities_maintenance": 2_100.0,
    "utilities": 3_100.0,
    "professional_services": 4_800.0,
    "it_services": 6_200.0,
    "construction": 12_000.0,
}
REPRICED_CATEGORIES = {"construction", "facilities_maintenance", "medical_supplies"}
BURST_CATEGORIES = ["professional_services", "it_services", "facilities_maintenance"]

STREETS = [
    "Maple", "Cedar", "Harbor", "Juniper", "Granite", "Willow", "Summit",
    "Orchard", "Foundry", "Larkspur", "Quarry", "Meadow", "Beacon", "Tannery",
]
STREET_TYPES = ["St", "Ave", "Rd", "Blvd", "Way"]
CITIES = ["Northfield", "Eastbrook", "Lakemont", "Riverton", "Westhaven"]

SCENARIO_NONE = "none"
SCENARIO_INFLATED = "inflated_amount"
SCENARIO_DUPLICATE = "duplicate_payment"
SCENARIO_SPLIT = "split_below_threshold"
SCENARIO_BURST = "new_vendor_burst"


@dataclass
class SyntheticPayments:
    """The three tables written by :func:`write_payments`."""

    transactions: pd.DataFrame
    vendors: pd.DataFrame
    key: pd.DataFrame


def _address(rng: np.random.Generator) -> str:
    return (
        f"{int(rng.integers(10, 990))} {rng.choice(STREETS)} {rng.choice(STREET_TYPES)}, "
        f"{rng.choice(CITIES)}, XX 9{int(rng.integers(0, 10_000)):04d}"
    )


def _new_vendor(rng: np.random.Generator, number: int, first_month: int) -> dict:
    category = str(rng.choice(list(CATEGORIES)))
    departments = rng.choice(np.arange(1, 13), size=2, replace=False)
    return {
        "vendor_num": number,
        "vendor_id": f"V{number:05d}",
        "vendor_name": f"Synthetic Vendor {number:05d}",
        "category": category,
        "address": _address(rng),
        "first_month": first_month,
        "median_amount": CATEGORIES[category] * float(np.exp(rng.normal(0.0, 0.5))),
        "sigma": float(rng.uniform(0.2, 0.45)),
        "rate": float(rng.gamma(1.2, 1.6)),
        "round_biller": bool(rng.random() < 0.15),
        "dept_primary": f"D{int(departments[0]):02d}",
        "dept_secondary": f"D{int(departments[1]):02d}",
    }


def _payment_methods(rng: np.random.Generator, month_index: int, size: int) -> np.ndarray:
    """Payment method mix; an instant-transfer option is adopted from month 14."""
    instant = float(np.clip((month_index - 13) / 10.0, 0.0, 1.0)) * 0.25
    probabilities = [0.55, 0.30 - instant, 0.15, instant]
    return rng.choice(["ach", "check", "card", "instant_transfer"], size=size, p=probabilities)


def _price_level(month_index: int, category: str) -> float:
    level = 1.04 ** (month_index / 12.0)
    if month_index >= 18 and category in REPRICED_CATEGORIES:
        level *= 1.12
    return level


def generate_payments(
    seed: int = 7,
    n_months: int = 24,
    start: str = "2023-01-01",
    n_vendors: int = 300,
    unlabeled_tail_months: int = 2,
) -> SyntheticPayments:
    """Generate fictional payment transactions with labelled test scenarios.

    Parameters
    ----------
    seed:
        Seed for the random number generator. The same seed and arguments give
        the same tables.
    n_months:
        Number of calendar months to generate.
    start:
        First day of the first month.
    n_vendors:
        Vendors active from the first month. A few more register every month.
    unlabeled_tail_months:
        Labels are left blank for this many final months, imitating review
        outcomes that are not yet known.
    """
    if n_months < 6:
        raise ValueError("n_months must be at least 6")
    rng = np.random.default_rng(seed)
    months = pd.period_range(pd.Timestamp(start), periods=n_months, freq="M")
    data_end = months[-1].end_time.normalize()

    vendors: list[dict] = [_new_vendor(rng, i + 1, 0) for i in range(n_vendors)]
    # A few ordinary vendors share an address (for example, one office building).
    for vendor in vendors:
        if rng.random() < 0.03:
            vendor["address"] = vendors[int(rng.integers(0, n_vendors))]["address"]

    rows: list[pd.DataFrame] = []
    scale = n_months / 24.0

    for mi, month in enumerate(months):
        if mi > 0:
            for _ in range(int(rng.poisson(6))):
                vendors.append(_new_vendor(rng, len(vendors) + 1, mi))

        month_start = month.start_time.normalize()
        month_end = month.end_time.normalize()
        all_days = pd.date_range(month_start, month_end).to_numpy()
        business_days = pd.bdate_range(month_start, month_end).to_numpy()

        active = pd.DataFrame([v for v in vendors if v["first_month"] <= mi and v["rate"] > 0])
        counts = rng.poisson(active["rate"].to_numpy())
        idx = np.repeat(np.arange(len(active)), counts)
        n = len(idx)
        base = active.iloc[idx].reset_index(drop=True)

        weekend = rng.random(n) < 0.03
        dates = np.where(weekend, rng.choice(all_days, n), rng.choice(business_days, n))
        level = np.array([_price_level(mi, c) for c in base["category"]])
        amounts = base["median_amount"].to_numpy() * np.exp(rng.normal(0.0, 1.0, n) * base["sigma"].to_numpy()) * level
        # Occasional legitimate one-off large purchases.
        one_off = rng.random(n) < 0.007
        amounts = np.where(one_off, amounts * rng.uniform(3.0, 6.0, n), amounts)
        amounts = np.where(base["round_biller"].to_numpy(), np.round(amounts / 50.0) * 50.0, amounts)
        amounts = np.maximum(np.round(amounts, 2), 5.0)

        secondary = rng.random(n) < 0.2
        frame = pd.DataFrame(
            {
                "date": dates,
                "vendor_num": base["vendor_num"].to_numpy(),
                "department_id": np.where(secondary, base["dept_secondary"], base["dept_primary"]),
                "amount": amounts,
                "payment_method": _payment_methods(rng, mi, n),
                "scenario": SCENARIO_NONE,
            }
        )

        # Scenario A: inflated amounts. Common early, rarer later.
        p_inflated = 0.02 if mi < 12 * scale else max(0.004, 0.02 - 0.0016 * (mi - 12 * scale) / scale)
        inflated = rng.random(n) < p_inflated
        frame.loc[inflated, "amount"] = np.round(
            frame.loc[inflated, "amount"] * rng.uniform(3.0, 8.0, int(inflated.sum())), 2
        )
        frame.loc[inflated, "scenario"] = SCENARIO_INFLATED
        rows.append(frame)

        # Scenario C: several payments just below the approval threshold.
        if mi >= 12 * scale:
            established = [v for v in vendors if v["first_month"] <= mi - 3 and v["rate"] > 0]
            n_events = int(round(1 + 4 * (mi - 12 * scale) / max(1.0, n_months - 12 * scale - 1)))
            for _ in range(n_events):
                vendor = established[int(rng.integers(0, len(established)))]
                k = int(rng.integers(3, 6))
                first_day = month_start + pd.Timedelta(days=int(rng.integers(0, 24)))
                days = [min(first_day + pd.Timedelta(days=int(d)), month_end) for d in rng.integers(0, 4, k)]
                rows.append(
                    pd.DataFrame(
                        {
                            "date": days,
                            "vendor_num": vendor["vendor_num"],
                            "department_id": vendor["dept_primary"],
                            "amount": np.round(APPROVAL_THRESHOLD * rng.uniform(0.90, 0.995, k), 2),
                            "payment_method": _payment_methods(rng, mi, k),
                            "scenario": SCENARIO_SPLIT,
                        }
                    )
                )

        # Scenario D: a newly registered vendor receives a burst of round payments.
        if mi >= 14 * scale:
            n_bursts = 1 + int(rng.random() < (mi - 14 * scale) / max(1.0, n_months - 14 * scale))
            for _ in range(n_bursts):
                vendor = _new_vendor(rng, len(vendors) + 1, mi)
                vendor["category"] = str(rng.choice(BURST_CATEGORIES))
                vendor["rate"] = 0.0  # no ordinary activity afterwards
                if rng.random() < 0.6:
                    vendor["address"] = vendors[int(rng.integers(0, n_vendors))]["address"]
                vendors.append(vendor)
                k = int(rng.integers(6, 13))
                first_day = month_start + pd.Timedelta(days=int(rng.integers(0, 10)))
                days = pd.to_datetime([first_day + pd.Timedelta(days=int(d)) for d in rng.integers(0, 21, k)])
                days = days[days <= data_end]
                k = len(days)
                if k == 0:
                    continue
                rows.append(
                    pd.DataFrame(
                        {
                            "date": days,
                            "vendor_num": vendor["vendor_num"],
                            "department_id": vendor["dept_primary"],
                            "amount": 500.0 * rng.integers(4, 20, k),
                            "payment_method": _payment_methods(rng, mi, k),
                            "scenario": SCENARIO_BURST,
                        }
                    )
                )

    tx = pd.concat(rows, ignore_index=True)
    tx["date"] = pd.to_datetime(tx["date"]).dt.normalize()
    tx = tx.sort_values(["date", "vendor_num"], kind="mergesort").reset_index(drop=True)
    sequence = tx.groupby("vendor_num").cumcount() + 1
    tx["invoice_number"] = [f"INV-{v:05d}-{s:04d}" for v, s in zip(tx["vendor_num"], sequence)]

    # Scenario B: an invoice is paid a second time. The second payment is labelled.
    candidates = tx.index[(tx["scenario"] == SCENARIO_NONE) & (rng.random(len(tx)) < 0.005)]
    duplicates = tx.loc[candidates].copy()
    duplicates["date"] = duplicates["date"] + pd.to_timedelta(rng.integers(1, 21, len(duplicates)), unit="D")
    duplicates = duplicates[duplicates["date"] <= data_end].copy()
    altered = rng.random(len(duplicates)) < 0.3
    duplicates["invoice_number"] = np.where(
        altered, duplicates["invoice_number"] + "-A", duplicates["invoice_number"]
    )
    duplicates["scenario"] = SCENARIO_DUPLICATE

    tx = pd.concat([tx, duplicates], ignore_index=True)
    tx = tx.sort_values(["date", "vendor_num", "invoice_number"], kind="mergesort").reset_index(drop=True)
    tx["transaction_id"] = [f"T{i:06d}" for i in range(1, len(tx) + 1)]
    tx["vendor_id"] = [f"V{v:05d}" for v in tx["vendor_num"]]
    tx["true_label"] = (tx["scenario"] != SCENARIO_NONE).astype(int)

    label = tx["true_label"].astype("Int64")
    if unlabeled_tail_months > 0:
        cutoff = months[-unlabeled_tail_months].start_time.normalize()
        label = label.mask(tx["date"] >= cutoff)
    tx["label"] = label

    transactions = tx[
        ["transaction_id", "date", "vendor_id", "department_id", "amount", "payment_method", "invoice_number", "label"]
    ].copy()
    key = tx[["transaction_id", "true_label", "scenario"]].copy()

    vendor_table = pd.DataFrame(vendors)
    vendor_table["registered_date"] = [months[m].start_time.normalize() for m in vendor_table["first_month"]]
    used = set(tx["vendor_id"])
    vendor_table = vendor_table[vendor_table["vendor_id"].isin(used)]
    vendor_table = vendor_table[["vendor_id", "vendor_name", "category", "address", "registered_date"]]
    return SyntheticPayments(transactions, vendor_table.reset_index(drop=True), key)


def write_payments(out_dir: str | Path, **kwargs) -> dict[str, Path]:
    """Generate the synthetic payment tables and write them as CSV files."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = generate_payments(**kwargs)
    paths = {
        "transactions": out / "synthetic_payments.csv",
        "vendors": out / "synthetic_vendors.csv",
        "key": out / "synthetic_payments_key.csv",
    }
    options = {"index": False, "lineterminator": "\n", "date_format": "%Y-%m-%d"}
    data.transactions.to_csv(paths["transactions"], float_format="%.2f", **options)
    data.vendors.to_csv(paths["vendors"], **options)
    data.key.to_csv(paths["key"], **options)
    return paths
