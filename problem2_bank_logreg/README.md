# Problem 02 – Term-deposit prediction with Logistic Regression

Data: Bank Marketing (`bank-full.csv`, 45,211 rows, 16 features + target `y`, no missing values, `;` separated).

## Approach
1. Load data, check balance: only **11.7 % "yes"**, so accuracy alone is misleading.
2. Features: 7 numeric (standardised) and 9 categorical (one-hot, first level dropped). `unknown` is kept as its own category. Added a flag `was_contacted_before` (`pdays != -1`).
3. Stratified 80/20 train/test split (seed 42); 5-fold CV on the training part.
4. Two Logistic Regression models in one sklearn `Pipeline` (so scaling/encoding is fit on training data only): plain, and `class_weight="balanced"`.
5. Evaluate with precision, recall, F1, ROC-AUC and the confusion matrix.

## Results (test set, 9,043 rows)
| Model | Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | ROC-AUC | CV AUC |
|---|---|---|---|---|---|---|
| Plain LR | 0.901 | 0.644 | 0.348 | 0.452 | 0.906 | 0.907 |
| Balanced LR | 0.846 | 0.418 | 0.813 | 0.552 | 0.908 | 0.910 |

Confusion matrices ([[TN, FP],[FN, TP]]): plain `[[7782,203],[690,368]]`, balanced `[[6787,1198],[198,860]]`.

## Findings
- Both models rank customers equally well (AUC ≈ 0.91, stable across CV). They differ only in the operating point.
- The plain model has higher accuracy but misses ~65 % of subscribers. The balanced model finds 81 % of them at the cost of more false alarms, which is usually the better trade-off for a marketing campaign where a missed customer costs more than an extra call.
- Strongest positive drivers (log-odds): previous-campaign success (`poutcome_success` +2.5), call `duration` (+1.5), contact in March/October/September/December. Negative: `contact = unknown`, housing loan, personal loan, and months May–Aug/Nov/Jan.
- Caveat: `duration` is only known after the call, so it is not usable for pre-call targeting; drop it for a deployable model.

## Run
```
pip install pandas scikit-learn matplotlib
python train_logreg.py path/to/bank-full.csv .
```
Outputs: `metrics.json`, `coefficients.csv`, `results.png`.
