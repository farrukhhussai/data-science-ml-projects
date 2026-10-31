"""
Handwritten Digit Recognition - classical ML vs neural network
Author: Farrukh Hussain

Dataset: scikit-learn digits (1,797 images, 8x8 px, 10 classes) - ships with
scikit-learn so the project runs offline. Compares k-NN, SVM (RBF) with
grid-searched hyper-parameters, Random Forest and a Multi-Layer Perceptron,
then shows the confusion matrix and the digits the best model got wrong.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
os.makedirs(OUT, exist_ok=True)


def main():
    d = load_digits()
    X_tr, X_te, y_tr, y_te, img_tr, img_te = train_test_split(d.data, d.target, d.images, test_size=.25,
                                                              stratify=d.target, random_state=0)
    svm = GridSearchCV(make_pipeline(StandardScaler(), SVC()), {"svc__C": [1, 10, 100], "svc__gamma": ["scale", .01, .001]}, cv=5)
    models = {"k-NN (k=3)": KNeighborsClassifier(3), "SVM (RBF, tuned)": svm,
              "Random Forest": RandomForestClassifier(400, random_state=0),
              "MLP (128-64)": make_pipeline(StandardScaler(), MLPClassifier((128, 64), max_iter=600, random_state=0))}
    scores = {}
    for name, m in models.items():
        m.fit(X_tr, y_tr); scores[name] = accuracy_score(y_te, m.predict(X_te)); print(f"{name:18s} accuracy = {scores[name]:.4f}")
    print("Best SVM params:", svm.best_params_)
    best = max(scores, key=scores.get); pred = models[best].predict(X_te)

    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax, cmap="Blues", colorbar=False); ax.set_title(f"{best} - confusion matrix")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "confusion_matrix.png"), dpi=120); plt.close()

    wrong = np.where(pred != y_te)[0][:10]
    if len(wrong):
        fig, axes = plt.subplots(1, len(wrong), figsize=(1.6 * len(wrong), 2.2))
        for a, i in zip(np.atleast_1d(axes), wrong):
            a.imshow(img_te[i], cmap="gray_r"); a.set_title(f"T:{y_te[i]} P:{pred[i]}", fontsize=8); a.axis("off")
        plt.tight_layout(); plt.savefig(os.path.join(OUT, "misclassified.png"), dpi=120)


if __name__ == "__main__":
    main()
