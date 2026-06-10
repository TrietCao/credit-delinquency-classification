# Credit Delinquency Risk Classification

Predicting **serious 2-year delinquency** on the *Give Me Some Credit* dataset — a study in
doing **imbalanced classification** honestly (SMOTE, the right metric, an honest confusion matrix).

🔗 **Repo:** https://github.com/TrietCao/credit-delinquency-classification

## Problem
Lenders lose the most on borrowers who fall 90+ days behind. Flagging them early means safer
lending. Target: `SeriousDlqin2yrs` — will a customer experience serious delinquency within 24 months?

## Data
`GiveMeSomeCredit.xlsx` — **150,000** borrower records → **140,117** after cleaning.
Severely imbalanced: only **6.7%** are defaulters.

## Approach
1. Mean/mode imputation (missing income & dependents), duplicate removal, Z-score outlier trimming
2. Feature engineering: combine three past-due counts into `TotalTimesPastDue` (checked with VIF)
3. **SMOTE** on the training set *only* (applied after the train/test split — no leakage)
4. Compare 6 models (KNN, Naive Bayes, Logistic Regression, Decision Tree, Random Forest, XGBoost), select by **F1-macro**
5. Evaluate with confusion matrix and ROC-AUC

## Results — Random Forest + SMOTE
| Metric | Score |
|---|---|
| Accuracy | **89.4%** |
| ROC-AUC | **0.78** |
| Macro F1 | 0.59 |

**Reading it honestly:** with 93% non-defaulters, accuracy alone is misleading — a model that
always predicts "No" still looks good. ROC-AUC 0.78 shows the model genuinely separates risk,
and the confusion matrix exposes the real trade-off between catching defaulters and false alarms.

Slide summary: [`Credit_Delinquency_Classification.pptx`](Credit_Delinquency_Classification.pptx).

## Run it
```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost matplotlib seaborn openpyxl statsmodels
jupyter notebook GiveMeSomeCredit.ipynb
```

## Stack
Python · pandas · scikit-learn · imbalanced-learn (SMOTE) · XGBoost · statsmodels (VIF)
