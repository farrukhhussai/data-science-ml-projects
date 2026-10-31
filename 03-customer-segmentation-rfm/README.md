# E-commerce Customer Segmentation — RFM + K-Means

**Author:** Farrukh Hussain · Electrical Engineer (10+ yrs) · MEng ECE, University of Windsor

**Tech:** Python · scikit-learn · Pandas

## Why it matters

Marketing teams need to treat Champions, new customers and customers about to leave differently.

## Approach

- RFM features (Recency, Frequency, Monetary) from a transaction log
- Log-transform + scaling, K-Means with elbow and silhouette analysis
- Automatic business naming of segments with a recommended action; exports `customer_segments.csv`
- Works with the UCI Online Retail dataset via `--csv`

## Results

```text
Silhouette by k: {2: 0.425, 3: 0.465, 4: 0.485, 5: 0.451, 6: 0.446, 7: 0.455, 8: 0.42} -> using k = 4
         customers  Recency  Frequency  Monetary                             segment
cluster                                                                             
0              465     10.0       23.0  136144.0         Champions - reward & upsell
1              720    244.0        3.0    8657.0  At risk / lost - win-back campaign
2              778     28.0        8.0   22311.0        Regulars - loyalty programme
3              537     15.0        1.0    3948.0   New customers - onboarding offers
```

![segments.png](images/segments.png)

## How to run

```bash
pip install -r requirements.txt
python customer_segmentation.py [--csv OnlineRetail.csv]
```

> **Data note:** the project generates a realistic, engineering-based synthetic dataset so it runs anywhere with no download. The same pipeline can be pointed at real measurements (lab, SCADA, smart-meter or public Kaggle data).
