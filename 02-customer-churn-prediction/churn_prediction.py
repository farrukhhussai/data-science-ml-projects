"""
Telecom Customer Churn Prediction - end-to-end ML with business cost analysis
Author: Farrukh Hussain

Works with the public IBM Telco Customer Churn CSV
(https://www.kaggle.com/datasets/blastchar/telco-customer-churn) if you pass
--csv; otherwise a realistic synthetic dataset with the same columns is generated.
Steps: EDA -> preprocessing pipeline -> Logistic Regression vs Random Forest vs
Gradient Boosting -> ROC -> choose decision threshold that minimises business cost
(retention offer Rs 500 vs lost customer Rs 6,000).
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, RocCurveDisplay

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(0)


def synthetic(n=7000):
    tenure = RNG.integers(0, 72, n)
    contract = RNG.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .25, .2])
    internet = RNG.choice(["DSL", "Fiber optic", "No"], n, p=[.35, .45, .2])
    payment = RNG.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n)
    tech = RNG.choice(["Yes", "No"], n); senior = RNG.choice([0, 1], n, p=[.84, .16])
    monthly = np.round(20 + 50 * (internet == "Fiber optic") + 25 * (internet == "DSL") + RNG.normal(15, 10, n), 2).clip(18)
    logit = (-1.2 + 1.6 * (contract == "Month-to-month") - .8 * (contract == "Two year") - .04 * tenure
             + .7 * (internet == "Fiber optic") + .5 * (payment == "Electronic check") - .5 * (tech == "Yes")
             + .4 * senior + .01 * (monthly - 65))
    churn = np.where(RNG.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")
    return pd.DataFrame({"tenure": tenure, "Contract": contract, "InternetService": internet, "PaymentMethod": payment,
                         "TechSupport": tech, "SeniorCitizen": senior, "MonthlyCharges": monthly,
                         "TotalCharges": np.round(monthly * tenure, 2), "Churn": churn})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv"); a = ap.parse_args()
    df = pd.read_csv(a.csv) if a.csv else synthetic()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df = df.drop(columns=[c for c in ["customerID"] if c in df])
    y = (df.pop("Churn") == "Yes").astype(int)
    print(f"Customers: {len(df)} | churn rate: {y.mean():.1%}")

    num = [c for c in ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"] if c in df]
    cat = [c for c in df.columns if c not in num]
    pre = ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    X_tr, X_te, y_tr, y_te = train_test_split(df, y, test_size=.25, stratify=y, random_state=0)

    models = {"Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
              "Random Forest": RandomForestClassifier(400, min_samples_leaf=5, class_weight="balanced", random_state=0),
              "Gradient Boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=.05, random_state=0)}
    fig, ax = plt.subplots(figsize=(6, 6)); best, best_auc = None, 0
    for name, m in models.items():
        pipe = Pipeline([("pre", pre), ("clf", m)]).fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]; auc = roc_auc_score(y_te, p)
        print(f"{name:20s} ROC-AUC = {auc:.3f}")
        RocCurveDisplay.from_predictions(y_te, p, name=name, ax=ax)
        if auc > best_auc:
            best, best_auc, best_p = name, auc, p
    ax.set_title("Churn model comparison"); plt.tight_layout(); plt.savefig(os.path.join(OUT, "roc_curves.png"), dpi=120); plt.close()

    OFFER, LOST = 500, 6000                                     # PKR
    ths = np.linspace(.05, .95, 91)
    cost = [((best_p >= t) * OFFER).sum() + ((best_p < t) & (y_te == 1)).sum() * LOST
            + ((best_p >= t) & (y_te == 1)).sum() * LOST * .6 for t in ths]   # offer saves 40 % of churners
    t_best = ths[int(np.argmin(cost))]; no_action = y_te.sum() * LOST
    print(f"\nBest model: {best}. Optimal threshold {t_best:.2f}")
    print(f"Cost with no retention campaign : Rs {no_action:,.0f}")
    print(f"Cost with ML-targeted campaign  : Rs {min(cost):,.0f}  (saving {1 - min(cost) / no_action:.1%})")

    plt.figure(figsize=(7, 4)); plt.plot(ths, np.array(cost) / 1e6, color="#c8a84b")
    plt.axvline(t_best, ls="--", color="#0ea5e9"); plt.xlabel("decision threshold"); plt.ylabel("total cost (Rs million)")
    plt.title("Choosing the threshold by business cost"); plt.tight_layout(); plt.savefig(os.path.join(OUT, "cost_curve.png"), dpi=120)


if __name__ == "__main__":
    main()
