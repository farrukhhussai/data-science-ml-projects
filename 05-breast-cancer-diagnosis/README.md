# Breast Cancer Diagnosis — Interpretable, Recall-focused ML

**Author:** Farrukh Hussain · Electrical Engineer (10+ yrs) · MEng ECE, University of Windsor

**Tech:** Python · scikit-learn

## Why it matters

In screening, a missed cancer (false negative) is far worse than a false alarm, so the model is tuned for high recall and explained feature by feature.

## Approach

- Wisconsin Diagnostic Breast Cancer dataset (569 samples, 30 features)
- Stratified 5-fold CV comparison: Logistic Regression, SVM, Random Forest
- Lowered decision threshold (0.3) to prioritise recall on malignant cases
- Permutation importance for model explainability

## Results

```text
Logistic Regression  CV ROC-AUC = 0.9920
SVM (RBF)            CV ROC-AUC = 0.9928
Random Forest        CV ROC-AUC = 0.9856

Test ROC-AUC 0.9962 | threshold 0.3: recall (malignant) 0.962
              precision    recall  f1-score   support

      benign       0.98      0.99      0.98        90
   malignant       0.98      0.96      0.97        53

    accuracy                           0.98       143
   macro avg       0.98      0.98      0.98       143
weighted avg       0.98      0.98      0.98       143
```

![feature_importance.png](images/feature_importance.png)

## How to run

```bash
pip install -r requirements.txt
python breast_cancer_diagnosis.py
```
