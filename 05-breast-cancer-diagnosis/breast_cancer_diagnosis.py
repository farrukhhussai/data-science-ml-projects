"""
Breast Cancer Diagnosis (Wisconsin Diagnostic dataset) - interpretable ML
Author: Farrukh Hussain

569 tumour samples, 30 features computed from digitised fine-needle aspirate
images. Goal: malignant vs benign. In medical screening a missed cancer
(false negative) is far worse than a false alarm, so the model is tuned for
high recall and explained with permutation importance.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, recall_score, roc_auc_score

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
os.makedirs(OUT, exist_ok=True)


def main():
    d = load_breast_cancer(as_frame=True)
    X, y = d.data, 1 - d.target                                 # 1 = malignant
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.25, stratify=y, random_state=42)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    models = {"Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
              "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
              "Random Forest": RandomForestClassifier(500, random_state=0)}
    for n, m in models.items():
        print(f"{n:20s} CV ROC-AUC = {cross_val_score(m, X_tr, y_tr, cv=cv, scoring='roc_auc').mean():.4f}")

    model = models["Logistic Regression"].fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]
    th = 0.3                                                    # lower threshold -> fewer missed cancers
    pred = (p >= th).astype(int)
    print(f"\nTest ROC-AUC {roc_auc_score(y_te, p):.4f} | threshold {th}: recall (malignant) {recall_score(y_te, pred):.3f}")
    print(classification_report(y_te, pred, target_names=["benign", "malignant"]))

    imp = permutation_importance(model, X_te, y_te, n_repeats=30, random_state=0, scoring="roc_auc")
    s = pd.Series(imp.importances_mean, index=X.columns).sort_values().tail(10)
    s.plot.barh(figsize=(7, 5), color="#0ea5e9", title="Permutation importance (top 10)")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "feature_importance.png"), dpi=120)


if __name__ == "__main__":
    main()
