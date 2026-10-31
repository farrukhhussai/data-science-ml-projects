# Telecom Customer Churn Prediction with Business-Cost Optimisation

**Author:** Farrukh Hussain · Electrical Engineer (10+ yrs) · MEng ECE, University of Windsor

**Tech:** Python · scikit-learn · Pandas

## Why it matters

Keeping a customer is far cheaper than winning a new one. The model finds customers likely to leave, and the decision threshold is chosen by **money saved**, not only by accuracy.

## Approach

- Preprocessing pipeline (scaling + one-hot encoding) with scikit-learn `ColumnTransformer`
- Logistic Regression vs Random Forest vs Gradient Boosting, compared by ROC-AUC
- Cost curve: retention offer Rs 500 vs lost customer Rs 6,000 → optimal threshold
- Runs on the public IBM Telco Churn CSV (`--csv`) or on built-in synthetic data

## Results

```text
Customers: 7000 | churn rate: 24.0%
Logistic Regression  ROC-AUC = 0.799
Random Forest        ROC-AUC = 0.790
Gradient Boosting    ROC-AUC = 0.787

Best model: Logistic Regression. Optimal threshold 0.47
Cost with no retention campaign : Rs 2,520,000
Cost with ML-targeted campaign  : Rs 2,120,100  (saving 15.9%)
```

![roc_curves.png](images/roc_curves.png)

![cost_curve.png](images/cost_curve.png)

## How to run

```bash
pip install -r requirements.txt
python churn_prediction.py [--csv WA_Fn-UseC_-Telco-Customer-Churn.csv]
```

> **Data note:** the project generates a realistic, engineering-based synthetic dataset so it runs anywhere with no download. The same pipeline can be pointed at real measurements (lab, SCADA, smart-meter or public Kaggle data).
