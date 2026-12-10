"""Problem 02: predict term-deposit subscription with Logistic Regression.

Usage: python train_logreg.py path/to/bank-full.csv [output_dir]
"""
import sys
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             roc_curve, accuracy_score, precision_recall_fscore_support)

SEED = 42
csv_path = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "."

df = pd.read_csv(csv_path, sep=";")
print("shape:", df.shape, "| missing values:", int(df.isna().sum().sum()))
print("target balance:\n", df["y"].value_counts(normalize=True).round(3))

y = (df["y"] == "yes").astype(int)
X = df.drop(columns="y")
num_cols = X.select_dtypes("number").columns.tolist()
cat_cols = X.select_dtypes("object").columns.tolist()

# 'unknown' is kept as its own category (it is informative, e.g. poutcome).
# Log-transform of skewed duration/campaign is not needed for LR once scaled, but
# pdays == -1 means "never contacted": add an explicit flag.
X = X.copy()
X["was_contacted_before"] = (X["pdays"] != -1).astype(int)
num_cols.append("was_contacted_before")

pre = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
])

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

def make(cw):
    return Pipeline([("pre", pre),
                     ("lr", LogisticRegression(max_iter=2000, class_weight=cw, random_state=SEED))])

results = {}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
models = {}
for name, cw in [("plain", None), ("balanced", "balanced")]:
    m = make(cw).fit(X_tr, y_tr)
    models[name] = m
    p = m.predict_proba(X_te)[:, 1]
    pred = (p >= 0.5).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y_te, pred, average="binary")
    results[name] = dict(
        accuracy=accuracy_score(y_te, pred), precision=pr, recall=rc, f1=f1,
        roc_auc=roc_auc_score(y_te, p),
        cv_roc_auc_mean=float(cross_val_score(make(cw), X_tr, y_tr, cv=cv, scoring="roc_auc").mean()),
        confusion_matrix=confusion_matrix(y_te, pred).tolist())
    print(f"\n=== {name} ===")
    print(classification_report(y_te, pred, target_names=["no", "yes"]))

# Coefficients of the balanced model
best = models["balanced"]
names = best.named_steps["pre"].get_feature_names_out()
coef = pd.Series(best.named_steps["lr"].coef_[0], index=names).sort_values()
top = pd.concat([coef.head(8), coef.tail(8)])
print("\nTop coefficients (log-odds):\n", top.round(3))
coef.to_csv(f"{out}/coefficients.csv", header=["coef"])

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for name, m in models.items():
    fpr, tpr, _ = roc_curve(y_te, m.predict_proba(X_te)[:, 1])
    ax[0].plot(fpr, tpr, label=f"{name} (AUC={results[name]['roc_auc']:.3f})")
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set(xlabel="FPR", ylabel="TPR", title="ROC curve"); ax[0].legend()
top.plot.barh(ax=ax[1]); ax[1].set_title("Largest coefficients (balanced model)")
plt.tight_layout(); plt.savefig(f"{out}/results.png", dpi=130)

json.dump(results, open(f"{out}/metrics.json", "w"), indent=2)
