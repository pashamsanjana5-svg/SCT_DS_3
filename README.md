# Task 03: Customer Purchase Prediction

> **Synthetic practice data.** The dataset is randomly generated. Findings are NOT real-world statistics.

## Objective
Predict whether a customer will purchase, using a Decision Tree Classifier.

## Dataset
`dataset/customers.csv`, 1500 records: Age, Job, Marital_Status, Education, Account_Balance, Contact_Method, Campaign_Contacts, Previous_Outcome, Purchased. Some patterns were built into the generator.

## Technologies
Python 3, VS Code

## Libraries
pandas, numpy, matplotlib, seaborn, scikit-learn, joblib

## Installation
From this task folder:

```bash
pip install -r requirements.txt
```

## How to run
```bash
python main.py
```
The dataset is created automatically if `dataset/` has no CSV file. Results go to `outputs/`.
To regenerate the data, delete the CSV and run again.

## Methodology
1. Remove duplicate and missing rows.
2. One-hot encode text columns into 0/1 columns.
3. Split 80% training / 20% testing, stratified.
4. Train a tree with max depth 4 and at least 20 samples per leaf to limit overfitting.
5. Evaluate on the test set and compare with a baseline that always guesses the most common class.

## Expected visualizations
- `confusion_matrix.png`
- `decision_tree.png`
- `feature_importance.png`

Also saved: `metrics.csv`, `predictions.csv`, `decision_tree_model.joblib`.

## Key findings
- Accuracy 75.7% against a 70.7% baseline.
- Precision 62.7%, recall 42.0%, F1-score 50.3%.
- A successful previous campaign was the most important feature, followed by number of contacts and account balance.

## Conclusion
The model is only modestly better than guessing and misses more than half of the buyers (low recall). Possible next steps are `class_weight="balanced"` or cross-validation. Only load `.joblib` files that you trust.
