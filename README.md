# Credit Card Fraud Detection

Compares Naive Bayes, Logistic Regression, Random Forest, AdaBoost, CatBoost, a CNN and an
autoencoder on highly unbalanced card transaction data (492 frauds in 284,807 rows).
The supervised models are trained on original, undersampled and SMOTE-oversampled data.

## Method
- Split by time: 60% training, 20% validation, 20% test.
- Resampling is applied to the training data only.
- Models are compared, and the CNN and autoencoder tuned, on validation. The test set is for final scores.

## Results
Chosen on validation (PR-AUC): **CatBoost, oversampled**.

| Model (training data) | Validation PR-AUC | Test recall | Test precision | Test F1 | Test PR-AUC |
|---|---|---|---|---|---|
| CatBoost (oversampled) | 0.785 | 0.79 | 0.75 | 0.77 | 0.81 |
| CatBoost (original) | 0.783 | 0.69 | 0.98 | 0.81 | 0.81 |
| Logistic Regression (oversampled) | 0.778 | 0.88 | 0.06 | 0.11 | 0.77 |
| Random Forest (original) | 0.761 | 0.63 | 0.98 | 0.76 | 0.78 |
| Random Forest (oversampled) | 0.751 | 0.77 | 0.94 | 0.85 | 0.82 |

All scores are in `model_results.csv`. Precision and recall use a 0.5 threshold (the autoencoder's is tuned).

## Limitations
- Validation has 57 frauds and test has 75, so small differences between the top models are not meaningful.
- PR-AUC ignores the threshold. Thresholds for the supervised models were not tuned.
- Earlier versions of this notebook were scored on the same test period, so the test scores may be slightly optimistic.

## Run it
1. Download `creditcard.csv` from the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into `data/`.
2. `pip install -r requirements.txt` (tested with Python 3.13).
3. Open and run `simple_fraud_detection.ipynb`.
