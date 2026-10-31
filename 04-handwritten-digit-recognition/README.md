# Handwritten Digit Recognition — Classical ML vs Neural Network

**Author:** Farrukh Hussain · Electrical Engineer (10+ yrs) · MEng ECE, University of Windsor

**Tech:** Python · scikit-learn

## Why it matters

Classic computer-vision benchmark used to compare algorithms fairly on the same data.

## Approach

- scikit-learn digits dataset (1,797 8×8 images) — runs fully offline
- k-NN, tuned SVM (GridSearchCV), Random Forest, MLP neural network
- Confusion matrix and gallery of misclassified digits

## Results

```text
k-NN (k=3)         accuracy = 0.9867
SVM (RBF, tuned)   accuracy = 0.9800
Random Forest      accuracy = 0.9778
MLP (128-64)       accuracy = 0.9711
Best SVM params: {'svc__C': 10, 'svc__gamma': 0.01}
```

![confusion_matrix.png](images/confusion_matrix.png)

![misclassified.png](images/misclassified.png)

## How to run

```bash
pip install -r requirements.txt
python digit_recognition.py
```
