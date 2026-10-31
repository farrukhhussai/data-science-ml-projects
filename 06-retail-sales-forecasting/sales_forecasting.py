"""
Retail Sales Forecasting (multi-store, 28 days ahead) with feature-engineered Gradient Boosting
Author: Farrukh Hussain

Approach used in Kaggle-style forecasting competitions (M5, Rossmann):
calendar features (day of week, month, Ramadan / Eid flags), promotions, lags
and rolling statistics, one global LightGBM-style model for all stores,
time-based validation (no shuffling!), compared with a seasonal-naive baseline.
Pass --csv with columns date, store, sales, promo to use your own data.
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(8)
HORIZON = 28
EID = pd.to_datetime(["2023-04-21", "2023-06-28", "2024-04-10", "2024-06-16", "2025-03-31", "2025-06-06"])


def synthetic(stores=10):
    dates = pd.date_range("2023-01-01", "2025-08-31", freq="D"); out = []
    for s in range(stores):
        level = RNG.uniform(200, 800); trend = RNG.uniform(-.02, .15)
        dow = np.array([1.0, .9, .9, .95, 1.1, 1.35, 1.25])[dates.dayofweek]
        yearly = 1 + .12 * np.sin(2 * np.pi * (dates.dayofyear - 80) / 365)
        promo = (RNG.random(len(dates)) < .08).astype(int)
        eid = np.zeros(len(dates))
        for e in EID:
            eid += np.exp(-np.clip((e - dates).days.values, 0, None) / 4) * ((e - dates).days.values >= 0)
        sales = level * (1 + trend * np.arange(len(dates)) / 365) * dow * yearly * (1 + .3 * promo) * (1 + .8 * eid)
        out.append(pd.DataFrame({"date": dates, "store": s, "sales": RNG.poisson(sales), "promo": promo}))
    return pd.concat(out)


def featurize(df):
    df = df.sort_values(["store", "date"]).copy()
    df["dow"], df["month"], df["doy"] = df.date.dt.dayofweek, df.date.dt.month, df.date.dt.dayofyear
    days_to_eid = np.min([np.where((e - df.date).dt.days >= 0, (e - df.date).dt.days, 999) for e in EID], axis=0)
    df["days_to_eid"] = np.minimum(days_to_eid, 60)
    g = df.groupby("store").sales
    for lag in [HORIZON, 35, 364]:                               # lags >= horizon -> no leakage
        df[f"lag_{lag}"] = g.shift(lag)
    df["roll_mean_28"] = g.shift(HORIZON).rolling(28).mean().reset_index(level=0, drop=True)
    df["roll_std_28"] = g.shift(HORIZON).rolling(28).std().reset_index(level=0, drop=True)
    return df.dropna()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv"); a = ap.parse_args()
    df = featurize(pd.read_csv(a.csv, parse_dates=["date"]) if a.csv else synthetic())
    cut = df.date.max() - pd.Timedelta(days=HORIZON)
    tr, te = df[df.date <= cut], df[df.date > cut]
    feats = [c for c in df.columns if c not in ("date", "sales")]
    m = HistGradientBoostingRegressor(max_iter=500, learning_rate=.05, categorical_features=[feats.index("store")], random_state=0)
    m.fit(tr[feats], tr.sales); pred = m.predict(te[feats])

    def wape(y, p): return np.abs(y - p).sum() / y.sum()
    print(f"Seasonal-naive (last year) WAPE : {wape(te.sales, te.lag_364):.3f}")
    print(f"Gradient Boosting WAPE          : {wape(te.sales, pred):.3f}")
    te = te.assign(pred=pred)
    agg = te.groupby("date")[["sales", "pred"]].sum(); hist = tr.groupby("date").sales.sum().tail(90)
    plt.figure(figsize=(12, 4)); plt.plot(hist, color="grey", label="history")
    plt.plot(agg.sales, color="#0ea5e9", label="actual"); plt.plot(agg.pred, "--", color="#c8a84b", label="forecast")
    plt.title("Total sales - 28-day forecast (all stores)"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "forecast.png"), dpi=120)


if __name__ == "__main__":
    main()
