"""Safety checks for the data pipeline. Run with:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features import (DAY, FEATURES, TARGET, TRAIN_END, VAL_END, add_features, forecast_rows,
                      load_data, snapshot, split_data)

ROOT = Path(__file__).resolve().parents[1]
DATA = next((p for p in (ROOT / "data" / "sale_data.xlsx", ROOT / "data" / "raw" / "sale_data.xlsx")
             if p.exists()), ROOT / "data" / "sale_data.xlsx")
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="data/sale_data.xlsx not found")


@pytest.fixture(scope="module")
def raw():
    return load_data(DATA)


def test_proceeds_and_price_are_never_inputs():
    assert not {"sold proceeds", "average price"} & set(FEATURES)


def test_feature_rows_match_input_rows(raw):
    assert len(add_features(raw)) == len(raw)


def test_splits_are_in_time_order(raw):
    train, val, test = split_data(add_features(raw))
    assert train[DAY].max() < val[DAY].min() <= val[DAY].max() < test[DAY].min()
    assert len(train) + len(val) + len(test) == len(raw)


def test_history_features_ignore_the_rows_own_price(raw):
    base = add_features(raw)
    row = base.iloc[5000]
    changed = raw.copy()
    hit = (changed.estate == row.estate) & (changed["tea grade"] == row["tea grade"]) & (changed[DAY] == row[DAY])
    changed.loc[hit, TARGET] *= 5
    after = add_features(changed)
    k = (base.estate == row.estate) & (base["tea grade"] == row["tea grade"]) & (base[DAY] == row[DAY])
    cols = ["Log_Previous", "Rolling_Log_3", "Rolling_Log_10", "Grade_History", "Grade_Recent_5", "Log_Trend"]
    assert np.allclose(base.loc[k, cols].fillna(0), after.loc[k, cols].fillna(0))


def test_forecast_uses_only_history_before_the_cutoff(raw):
    past = raw[raw[DAY] < TRAIN_END]
    future = raw[(raw[DAY] >= TRAIN_END) & (raw[DAY] < VAL_END)].head(200)
    state = snapshot(past)
    a = forecast_rows(future, state)
    b = forecast_rows(future.assign(**{TARGET: 1.0}), state)      # future prices must make no difference
    pd.testing.assert_frame_equal(a, b)
    assert a["Days_Since_Last_Sale"].dropna().ge(1).all()