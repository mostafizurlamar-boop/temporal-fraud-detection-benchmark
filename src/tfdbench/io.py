"""Reading transaction files."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class Columns:
    """Names of the columns the tool reads from a transaction file."""

    transaction_id: str = "transaction_id"
    date: str = "date"
    amount: str = "amount"
    vendor: str = "vendor_id"
    label: str = "label"


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes, used to record exactly which data was analysed."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_transactions(path: str | Path, columns: Columns | None = None, require_label: bool = False) -> pd.DataFrame:
    """Load a transaction CSV, check it, and return it in chronological order.

    The label column is optional. Where present it must hold 1 (known positive),
    0 (known negative) or blank (outcome not known).
    """
    columns = columns or Columns()
    df = pd.read_csv(path, dtype={columns.transaction_id: str, columns.vendor: str})

    required = [columns.transaction_id, columns.date, columns.amount, columns.vendor]
    if require_label:
        required.append(columns.label)
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError(
            f"{path}: missing required column(s) {missing}. Columns found: {list(df.columns)}. "
            "See docs/data_format.md, or pass the column names used in your file."
        )

    df[columns.date] = pd.to_datetime(df[columns.date], errors="coerce")
    df[columns.amount] = pd.to_numeric(df[columns.amount], errors="coerce")
    problems = {
        "an unreadable date": int(df[columns.date].isna().sum()),
        "a non-numeric amount": int(df[columns.amount].isna().sum()),
        "a blank vendor ID": int(df[columns.vendor].isna().sum()),
        "a blank transaction ID": int(df[columns.transaction_id].isna().sum()),
    }
    bad = {what: count for what, count in problems.items() if count}
    if bad:
        detail = "; ".join(f"{count} row(s) with {what}" for what, count in bad.items())
        raise ValueError(f"{path}: {detail}. Correct or remove these rows before running the tool.")
    if df[columns.transaction_id].duplicated().any():
        raise ValueError(f"{path}: values in '{columns.transaction_id}' must be unique.")

    if columns.label in df.columns:
        label = pd.to_numeric(df[columns.label], errors="coerce")
        unexpected = df[columns.label].notna() & ~label.isin([0, 1])
        if unexpected.any():
            raise ValueError(
                f"{path}: '{columns.label}' must be 1, 0 or blank; found {int(unexpected.sum())} other value(s)."
            )
        df[columns.label] = label.astype(float)

    return df.sort_values([columns.date, columns.transaction_id], kind="mergesort").reset_index(drop=True)
