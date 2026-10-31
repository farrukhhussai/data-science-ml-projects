# Multi-store Retail Sales Forecasting (28 days ahead)

**Author:** Farrukh Hussain · Electrical Engineer (10+ yrs) · MEng ECE, University of Windsor

**Tech:** Python · Pandas · scikit-learn

## Why it matters

Forecasting approach used in Kaggle competitions (M5, Rossmann): one global gradient-boosting model with calendar, holiday and lag features.

## Approach

- 10 stores, daily sales with weekly and yearly seasonality, promotions and Eid demand spikes
- Lag features ≥ forecast horizon (no data leakage), rolling mean/std, days-to-Eid
- Time-based validation (no shuffling) vs seasonal-naive baseline, measured with WAPE

## Results

```text
Seasonal-naive (last year) WAPE : 0.096
Gradient Boosting WAPE          : 0.042
```

![forecast.png](images/forecast.png)

## How to run

```bash
pip install -r requirements.txt
python sales_forecasting.py [--csv sales.csv]
```

> **Data note:** the project generates a realistic, engineering-based synthetic dataset so it runs anywhere with no download. The same pipeline can be pointed at real measurements (lab, SCADA, smart-meter or public Kaggle data).
