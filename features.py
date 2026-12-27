"""OLAX features. All price history ends before the sale day."""

import pandas as pd
import numpy as np

DAY, TARGET = "sale date", "average price"
KEYS = CAT = ["estate", "tea grade"]
TRAIN_END, VAL_END = "2025-09-01", "2026-03-01"
START = pd.Timestamp("2022-04-01")
# Set to True only if the quantity is known before the auction.
USE_KILOS = False
CALENDAR = [
    "Year",
    "Month",
    "Quarter",
    "Week",
    "Days",
    "Season_Sin",
    "Season_Cos",
    "Day_of_Week",
]
HISTORY = [
    "Log_Previous",
    "Rolling_Log_3",
    "Rolling_Log_5",
    "Rolling_Log_10",
    "Log_Trend",
    "Days_Since_Last_Sale",
    "Grade_History",
    "Grade_Recent_5",
    "Estate_History",
    "Volatility",
    "Recent",
    "Prior_Count",
    "Grade_Gap",
    "Previous_Kilos",
    "Market",
]
NUM = CALENDAR + HISTORY + (["Log_Kilos"] if USE_KILOS else [])
FEATURES = NUM + CAT


def load_data(path="data/sale_data.xlsx"):
    d = pd.read_excel(path)
    d.columns = d.columns.str.strip().str.lower()
    d = d[KEYS + [DAY, TARGET, "sold kilos"]].copy()
    d[DAY] = pd.to_datetime(d[DAY]).dt.normalize()
    for c in CAT:
        d[c] = d[c].astype("string").str.strip().replace("", pd.NA)
    for c in [TARGET, "sold kilos"]:
        d[c] = pd.to_numeric(d[c], errors="raise")
    return d


def calendar(d):
    dt = d[DAY].dt
    d["Year"], d["Month"], d["Quarter"] = dt.year, dt.month, dt.quarter
    d["Week"] = dt.isocalendar().week.astype(int)
    d["Day_of_Week"] = dt.day_of_week
    d["Days"] = (d[DAY] - START).dt.days
    angle = 2 * np.pi * dt.day_of_year / 365.25
    d["Season_Sin"], d["Season_Cos"] = np.sin(angle), np.cos(angle)
    d["Log_Kilos"] = np.log(d["sold kilos"])
    return d


def _fill_cold_starts(df):
    # Use the grade and estate's history when this pair has no prior sale.
    df["Estate_History"] = df["Estate_History"].fillna(0.0)
    anchor = df["Grade_History"] + df["Estate_History"]
    for col in ["Log_Previous", "Rolling_Log_3", "Rolling_Log_5", "Rolling_Log_10", "Recent"]:
        df[col] = df[col].fillna(anchor)
    for col in ["Grade_Gap", "Log_Trend"]:
        df[col] = df[col].fillna(0.0)
    return df


def add_features(d):
    f = calendar(d.sort_values(DAY, kind="stable").reset_index(drop=True).copy())
    # Combining lots first prevents one sale seeing another price from the same day.
    daily = (
        f.assign(value=f[TARGET] * f["sold kilos"])
        .groupby(KEYS + [DAY])[["value", "sold kilos"]]
        .sum(min_count=1)
        .reset_index()
        .sort_values(DAY)
    )
    daily["price"] = daily.value / daily["sold kilos"]
    g = daily.groupby(KEYS)
    daily["Previous_Price"] = g.price.shift()
    daily["Log_Previous"] = np.log(daily.Previous_Price)
    daily["Previous_Kilos"] = np.log(g["sold kilos"].shift())
    daily["Prior_Count"] = np.log1p(g.cumcount())
    daily["Days_Since_Last_Sale"] = g[DAY].diff().dt.days
    h = g["Log_Previous"]
    daily["Log_Trend"] = h.diff()
    for w in (3, 5, 10):
        daily[f"Rolling_Log_{w}"] = h.transform(
            lambda x: x.rolling(w, min_periods=1).mean()
        )
    daily["Recent"] = h.transform(lambda x: x.ewm(span=5, adjust=False).mean())
    daily["Volatility"] = h.transform(lambda x: x.rolling(10, min_periods=2).std())
    f = f.merge(
        daily.drop(columns=["price", "value", "sold kilos"]),
        on=KEYS + [DAY],
        how="left",
        validate="many_to_one",
    )
    grade = (
        f.assign(lp=np.log(f[TARGET]))
        .groupby(["tea grade", DAY], as_index=False)
        .lp.mean()
    )
    g = grade.groupby("tea grade").lp
    grade["Grade_History"] = g.transform(lambda x: x.shift().expanding().mean())
    grade["Grade_Recent_5"] = g.transform(
        lambda x: x.shift().rolling(5, min_periods=1).mean()
    )
    f = f.merge(
        grade.drop(columns="lp"),
        on=["tea grade", DAY],
        how="left",
        validate="many_to_one",
    )
    f["Grade_Gap"] = f.Log_Previous - f.Grade_Recent_5
    # Measure each estate's past performance relative to its grades.
    excess = np.log(f[TARGET]) - f["Grade_History"]
    est = (f.assign(excess=excess).groupby(["estate", DAY], as_index=False)
           ["excess"].mean().sort_values(DAY))
    est["Estate_History"] = est.groupby("estate")["excess"].transform(
        lambda x: x.shift().ewm(span=10, min_periods=1).mean()
    )
    # Compute the index before the merge to keep row indices aligned.
    daily_market = excess.groupby(f[DAY]).median().sort_index()
    index = daily_market.shift().rolling(5, min_periods=1).median().fillna(0.0)
    f["Market"] = f[DAY].map(index)
    f = f.merge(est.drop(columns="excess"), on=["estate", DAY],
                how="left", validate="many_to_one")
    return _fill_cold_starts(f)


def snapshot(past):
    day = past[DAY].max() + pd.Timedelta(days=1)
    probes = (
        past[KEYS]
        .drop_duplicates()
        .assign(**{DAY: day, TARGET: np.nan, "sold kilos": np.nan})
    )
    f = add_features(pd.concat([past, probes], ignore_index=True))
    return f.loc[f[DAY] == day, KEYS + HISTORY].reset_index(drop=True), day


def forecast_rows(query, state):
    table, day = state
    q = query[[DAY] + KEYS + ["sold kilos"]].copy()
    q[DAY] = pd.to_datetime(q[DAY]).dt.normalize()
    if not q[DAY].ge(day).all():
        raise ValueError("Choose a date after the history cutoff.")
    if "Estate_History" not in table:
        raise ValueError("Old snapshot. Retrain with Version A before starting Flask.")
    out = calendar(q).merge(table, how="left", on=KEYS, validate="many_to_one")
    out["Days_Since_Last_Sale"] += (out[DAY] - day).dt.days
    for c in ["Grade_History", "Grade_Recent_5"]:
        out[c] = out[c].fillna(
            out["tea grade"].map(table.groupby("tea grade")[c].first())
        )
    estate_levels = table.groupby("estate")["Estate_History"].first()
    out["Estate_History"] = out["Estate_History"].fillna(out["estate"].map(estate_levels))
    out["Market"] = out.Market.fillna(table.Market.iloc[0])
    out["Prior_Count"] = out.Prior_Count.fillna(0)
    return _fill_cold_starts(out)[FEATURES].set_axis(query.index)


def split_data(f):
    return (
        f[f[DAY] < TRAIN_END],
        f[(f[DAY] >= TRAIN_END) & (f[DAY] < VAL_END)],
        f[f[DAY] >= VAL_END],
    )


class Predictor:
    """Save the exact forecasting rule, including preprocessing and premium handling."""

    def __init__(self, pipe, grades, fallback, weights, ann=False):
        self.grades, self.fallback, self.weights = grades, fallback, weights
        self.prep = self.target = self.reg = self.network = None
        if pipe is not None:
            self.prep = pipe[0]
            self.target = pipe[1].transformer_
            fitted = pipe[1].regressor_
            if ann:
                # Only Dense layers matter at inference. Dropout is off.
                self.network = (fitted.act, fitted.net_.get_weights())
            else:
                self.reg = fitted

    def base(self, X):
        anchor = X["Log_Previous"].fillna(X["Grade_History"] + X["Estate_History"].fillna(0))
        return np.exp(anchor).fillna(self.fallback).to_numpy()

    def raw(self, X):
        if self.prep is None:
            return self.base(X)
        a = self.prep.transform(X)
        if self.network:
            act, weights = self.network
            a = a.astype("float32")
            for i in range(0, len(weights), 2):
                a = a @ weights[i] + weights[i + 1]
                if i < len(weights) - 2:
                    a = np.maximum(a, 0) if act == "relu" else np.tanh(a)
            y = a.ravel()
        else:
            y = self.reg.predict(a)
        return self.target.inverse_transform(y.reshape(-1, 1)).ravel()

    def predict(self, X):
        w = np.where(X["tea grade"].isin(self.grades), self.weights[1], self.weights[0])
        b = self.base(X)
        return b + w * (self.raw(X) - b)
