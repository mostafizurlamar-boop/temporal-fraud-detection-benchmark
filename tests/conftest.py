import pytest

from tfdbench.datasets import generate_payments, write_payments
from tfdbench.io import load_transactions


@pytest.fixture(scope="session")
def small_payments():
    """A small synthetic dataset: 12 months, labels blank in the final month."""
    return generate_payments(seed=3, n_months=12, n_vendors=120, unlabeled_tail_months=1)


@pytest.fixture(scope="session")
def small_payments_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    write_payments(out, seed=3, n_months=12, n_vendors=120, unlabeled_tail_months=1)
    return out


@pytest.fixture(scope="session")
def small_transactions(small_payments_dir):
    return load_transactions(small_payments_dir / "synthetic_payments.csv", require_label=True)
