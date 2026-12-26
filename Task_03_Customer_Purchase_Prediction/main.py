"""Task 03: Customer Purchase Prediction with a Decision Tree (SYNTHETIC data)."""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

BASE = Path(__file__).resolve().parent
DATA = BASE / "dataset" / "customers.csv"
OUT = BASE / "outputs"
CATEGORICAL = ["Job", "Marital_Status", "Education", "Contact_Method", "Previous_Outcome"]
NUMERIC = ["Age", "Account_Balance", "Campaign_Contacts"]


def generate_data(rows=1500):
    """Create synthetic marketing data with some built-in patterns."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "Age": rng.integers(18, 70, rows),
        "Job": rng.choice(["admin", "technician", "services", "management", "student", "retired"], rows),
        "Marital_Status": rng.choice(["single", "married", "divorced"], rows, p=[0.35, 0.53, 0.12]),
        "Education": rng.choice(["primary", "secondary", "tertiary"], rows, p=[0.2, 0.5, 0.3]),
        "Account_Balance": rng.normal(20000, 12000, rows).clip(0).round(2),
        "Contact_Method": rng.choice(["cellular", "telephone", "email"], rows, p=[0.6, 0.15, 0.25]),
        "Campaign_Contacts": rng.integers(1, 9, rows),
        "Previous_Outcome": rng.choice(["success", "failure", "unknown"], rows, p=[0.2, 0.25, 0.55]),
    })
    chance = (0.20 + 0.45 * (df["Previous_Outcome"] == "success")
              + 0.20 * (df["Account_Balance"] > 25000)
              + 0.10 * (df["Contact_Method"] == "cellular")
              - 0.04 * (df["Campaign_Contacts"] - 1)).clip(0.03, 0.95)
    df["Purchased"] = np.where(rng.random(rows) < chance, "yes", "no")
    df.to_csv(DATA, index=False)


def load_data():
    DATA.parent.mkdir(exist_ok=True)
    if not DATA.exists():
        generate_data()
    df = pd.read_csv(DATA)
    needed = set(CATEGORICAL + NUMERIC + ["Purchased"])
    if needed - set(df.columns):
        raise ValueError(f"Dataset is missing columns: {needed - set(df.columns)}")
    return df


def preprocess(df):
    """Remove bad rows, then one-hot encode text columns into 0/1 columns."""
    df = df.drop_duplicates().dropna()
    X = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, dtype=int)
    y = df["Purchased"].map({"no": 0, "yes": 1})
    return X, y


def train(X, y):
    # stratify keeps the same yes/no ratio in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    # Limiting depth and leaf size helps avoid overfitting
    model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=42)
    model.fit(X_train, y_train)
    return model, X_test, y_train, y_test


def evaluate(model, X_test, y_train, y_test):
    predictions = model.predict(X_test)
    # Baseline: always guess the most common answer
    baseline = (y_test == y_train.mode()[0]).mean()
    metrics = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-score", "Baseline accuracy"],
        "Value": [accuracy_score(y_test, predictions),
                  precision_score(y_test, predictions, zero_division=0),
                  recall_score(y_test, predictions, zero_division=0),
                  f1_score(y_test, predictions, zero_division=0),
                  baseline],
    }).round(3)
    print(metrics.to_string(index=False))
    metrics.to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame({"Actual": y_test, "Predicted": predictions}).to_csv(
        OUT / "predictions.csv", index=False)

    ConfusionMatrixDisplay.from_predictions(y_test, predictions,
                                            display_labels=["No", "Yes"], cmap="Blues")
    plt.title("Confusion Matrix (synthetic data)")
    plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png", dpi=150)
    plt.close()


def visualize_model(model, columns):
    plt.figure(figsize=(26, 12))
    plot_tree(model, feature_names=list(columns), class_names=["No", "Yes"],
              filled=True, rounded=True, fontsize=9)
    plt.title("Decision Tree (synthetic data)")
    plt.tight_layout()
    plt.savefig(OUT / "decision_tree.png", dpi=150)
    plt.close()

    importance = pd.Series(model.feature_importances_, index=columns)
    importance = importance[importance > 0].sort_values(ascending=False)
    print("\nMost important features:\n" + importance.round(3).to_string())
    plt.figure(figsize=(9, 5))
    sns.barplot(x=importance.values, y=importance.index)
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance.png", dpi=150)
    plt.close()


def main():
    try:
        OUT.mkdir(exist_ok=True)
        X, y = preprocess(load_data())
        model, X_test, y_train, y_test = train(X, y)
        evaluate(model, X_test, y_train, y_test)
        visualize_model(model, X.columns)
        # Save the column order too, so new data can be encoded the same way
        joblib.dump({"model": model, "columns": list(X.columns)}, OUT / "decision_tree_model.joblib")
        print(f"\nDone. Results saved in {OUT}")
    except (OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}")


if __name__ == "__main__":
    main()
