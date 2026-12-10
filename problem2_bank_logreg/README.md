# Problem 02 – Term-deposit prediction with Logistic Regression

Data: Bank Marketing (bank-full.csv, 45,211 rows, 16 features + target y, no missing values, ; separated).

## Approach / Methodology

**1. Checking the data:** First, I loaded the dataset and checked the target column (y). I noticed that only 11.7% of the clients actually said "yes" to the term deposit. Because the data is so imbalanced, looking at simple accuracy 
alone can be misleading—a model could just guess "no" every time and still look like it has high accuracy.

**2. Preparing the features:** There are 7 numeric columns and 9 categorical columns. I standardized the numeric ones so they are on the same scale, and used one-hot encoding for the categorical ones (dropping the first level). I kept 
unknown as its own separate category because sometimes missing info itself tells us something. I also created a new flag called was_contacted_before by checking if pdays != -1.

**3. Splitting the data:** I split the dataset into 80% for training and 20% for testing (using seed=42 so the split stays consistent). On the training part, I also used 5-fold cross-validation to make sure the model wasn't just 
memorizing the training data.

**4. Building the models:** I used a scikit-learn Pipeline to keep all the scaling and encoding strictly inside the training set, which prevents data leakage. I trained two Logistic Regression models: a standard/plain one, and a 
balanced one (class_weight="balanced") to force the model to pay more attention to the minority "yes" class.

**5. Evaluating performance:** Instead of relying on accuracy, I evaluated both models using Precision, Recall, F1-score, ROC-AUC, and the confusion matrix to see how well they actually catch potential subscribers.

## Results (test set, 9,043 rows)
| Model | Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | ROC-AUC | CV AUC |
|---|---|---|---|---|---|---|
| Plain LR | 0.901 | 0.644 | 0.348 | 0.452 | 0.906 | 0.907 |
| Balanced LR | 0.846 | 0.418 | 0.813 | 0.552 | 0.908 | 0.910 |

Confusion matrices ([[TN, FP],[FN, TP]]): plain `[[7782,203],[690,368]]`, balanced `[[6787,1198],[198,860]]`.

## Findings and my observations
- **Overall ranking vs. actual catching power**: Looking at the ROC-AUC scores (both are around 0.91 on the test set and stable in CV), both models are equally good at ranking who is more likely to subscribe. The real difference comes 
down to where we set the decision cutoff.

- **Why the Balanced model makes more sense here:** Even though the Plain LR model has a higher accuracy (0.901), it is way too conservative—it misses about 65% of the customers who would actually say yes (only catching 368 out of 
1,058). On the other hand, the Balanced LR model catches 81.3% of the "yes" customers (860 people). The trade-off is that it makes more false alarms (1,198 false positives), meaning the bank would call some people who aren't interested. 
However, in a real marketing campaign, missing out on a willing customer is usually much worse than wasting a quick phone call, so the balanced model is the better practical choice.

- **What drives a "yes" vs. "no":** Looking at the model weights (log-odds), the biggest positive signs that someone will subscribe are if they already said yes in a previous campaign (poutcome_success +2.5), if they stay on the phone 
for a long time (duration +1.5), and if they are contacted during specific months like March, October, September, or December. On the flip side, people with contact = unknown, people who already have a housing or personal loan, and 
calls made in May, August, November, or January are much less likely to subscribe.

- **An important catch (Data Leakage warning):** While duration (call length) is one of the strongest predictors, it's something we only know after the phone call is already finished. Because of this, we can't use it ahead of time to 
decide who to call. If the bank wants to actually deploy this model to pick who to call next, we would need to drop the duration column and retrain it.


## Run
```
pip install pandas scikit-learn matplotlib
python train_logreg.py path/to/bank-full.csv .
```
Outputs: `metrics.json`, `coefficients.csv`, `results.png`.
