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

## Conclusion
I chose CatBoost trained on the oversampled data because it had the highest PR-AUC on the validation set. On the test set it found 59 of the 75 frauds (recall 0.79), and about three out of every four transactions it flagged were really fraud (precision 0.75).

CatBoost trained on the original data scored almost the same on validation. On the test set it raised far fewer false alarms (precision 0.98) but also found fewer frauds (recall 0.69). Which one is better depends on whether a missed fraud or a false alarm costs more.

Some other models found more frauds, but most of their alerts were genuine transactions. Naive Bayes and the autoencoder did not work well on this data. I did not rely on accuracy, since marking every transaction as genuine would already score above 99%.

## Limitations
- There are very few frauds to evaluate on (57 in validation, 75 in test), so a difference of a few points between models could be chance.
- The supervised models use the default 0.5 threshold. Tuning it could change the balance between recall and precision.
- I changed the notebook after seeing earlier results on the same test data, so the test scores may be a little higher than on completely new data.

## Run it
1. Download `creditcard.csv` from the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into `data/`.
2. `pip install -r requirements.txt` (tested with Python 3.13).
3. Open and run `simple_fraud_detection.ipynb`.

## PrismaDV trial
I tried a research tool that suggests data checks from code. Results and notes are in [`prismadv_trial/`](prismadv_trial/).
