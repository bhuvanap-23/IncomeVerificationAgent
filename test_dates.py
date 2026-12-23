from unittest.mock import patch
import pytest
from samples import sample
from finance import read_csv, parse_day, analyze
from workflow import run
import ml
import pandas as pd
import numpy as np


@pytest.mark.parametrize(
    "bad", ["2025-02-29", "2026-13-03", "2026-01-1", "2026-01-01T00:00:00", "20260630"]
)
def test_reject_invalid(bad):
    with pytest.raises(ValueError):
        parse_day(bad)


def test_live_split_avoids_pandas_parser():
    with patch.object(
        pd, "to_datetime", side_effect=AssertionError("native date conversion")
    ):
        r = run(*sample(2))
    assert r["status"] == "SUPPORTED" and len(r["checks"]) == 12
    assert r["transactions"][0]["date"] == "2026-01-01"


def test_leap_year_missing_month_and_year_boundary():
    csv = b"id,date,account,source,description,amount,reference\nA,2023-12-31,a,X,X PAYROLL ACH,500,\nB,2024-02-29,a,X,X PAYROLL ACH,500,\n"
    d = read_csv(csv)
    assert ml.history(d)[1, 7] == 60
    assert analyze(d.assign(category="salary", confidence=1.0))[1]["monthly"] == {
        "2023-12": 50000,
        "2024-01": 0,
        "2024-02": 50000,
    }


def test_ordinal_history():
    d = read_csv(sample(2)[0])
    np.testing.assert_array_equal(
        ml.history(d), ml.history(d.assign(date=pd.to_datetime(d.date)))
    )
