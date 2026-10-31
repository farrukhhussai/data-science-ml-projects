"""
E-commerce Customer Segmentation with RFM Analysis + K-Means Clustering
Author: Farrukh Hussain

RFM = Recency (days since last order), Frequency (number of orders),
Monetary (total spend). Works with the UCI "Online Retail" dataset
(InvoiceNo, InvoiceDate, CustomerID, Quantity, UnitPrice) via --csv, or with a
generated transaction log. Output: segments with business names and actions.
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(2)


def synthetic_transactions(n_cust=2500):
    rows, start = [], pd.Timestamp("2025-01-01")
    for c in range(n_cust):
        kind = RNG.choice(["loyal", "regular", "new", "lost", "big"], p=[.15, .35, .2, .25, .05])
        n = {"loyal": RNG.integers(15, 40), "regular": RNG.integers(4, 12), "new": RNG.integers(1, 3),
             "lost": RNG.integers(1, 6), "big": RNG.integers(5, 15)}[kind]
        lo, hi = {"loyal": (0, 365), "regular": (60, 365), "new": (330, 365), "lost": (0, 150), "big": (100, 365)}[kind]
        spend = {"big": 25000, "loyal": 4000}.get(kind, 2500)
        for d in RNG.integers(lo, hi, n):
            rows.append((f"INV{len(rows)}", start + pd.Timedelta(days=int(d)), c, 1, RNG.lognormal(np.log(spend), .5)))
    return pd.DataFrame(rows, columns=["InvoiceNo", "InvoiceDate", "CustomerID", "Quantity", "UnitPrice"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv"); a = ap.parse_args()
    tx = pd.read_csv(a.csv, parse_dates=["InvoiceDate"], encoding="latin1") if a.csv else synthetic_transactions()
    tx = tx.dropna(subset=["CustomerID"]); tx = tx[(tx.Quantity > 0) & (tx.UnitPrice > 0)]
    tx["amount"] = tx.Quantity * tx.UnitPrice
    snapshot = tx.InvoiceDate.max() + pd.Timedelta(days=1)
    rfm = tx.groupby("CustomerID").agg(Recency=("InvoiceDate", lambda d: (snapshot - d.max()).days),
                                       Frequency=("InvoiceNo", "nunique"), Monetary=("amount", "sum"))
    X = StandardScaler().fit_transform(np.log1p(rfm))

    ks, inertia, sil = range(2, 9), [], []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=0).fit(X); inertia.append(km.inertia_); sil.append(silhouette_score(X, km.labels_))
    k_best = list(ks)[int(np.argmax(sil))]
    k_best = max(k_best, 4)                                     # at least 4 segments for marketing usefulness
    km = KMeans(k_best, n_init=10, random_state=0).fit(X); rfm["cluster"] = km.labels_
    print(f"Silhouette by k: { {k: round(float(s), 3) for k, s in zip(ks, sil)}} -> using k = {k_best}")

    prof = rfm.groupby("cluster").agg(customers=("Recency", "size"), Recency=("Recency", "median"),
                                      Frequency=("Frequency", "median"), Monetary=("Monetary", "median"))
    def name(r):
        if r.Recency < 60 and r.Frequency >= prof.Frequency.quantile(.7): return "Champions - reward & upsell"
        if r.Monetary >= prof.Monetary.max() * .8: return "Big spenders - VIP service"
        if r.Recency > 180: return "At risk / lost - win-back campaign"
        if r.Frequency <= 2: return "New customers - onboarding offers"
        return "Regulars - loyalty programme"
    prof["segment"] = prof.apply(name, axis=1)
    print(prof.round(0).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].plot(ks, inertia, "o-", color="#c8a84b"); ax[0].set_title("Elbow method"); ax[0].set_xlabel("k")
    xy = PCA(2).fit_transform(X)
    for c in sorted(rfm.cluster.unique()):
        m = rfm.cluster.values == c; ax[1].scatter(xy[m, 0], xy[m, 1], s=6, label=prof.loc[c, "segment"].split(" -")[0])
    ax[1].legend(fontsize=8); ax[1].set_title("Customer segments (PCA projection)")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "segments.png"), dpi=110)
    rfm.join(prof.segment, on="cluster").to_csv(os.path.join(os.path.dirname(OUT), "customer_segments.csv"))


if __name__ == "__main__":
    main()
