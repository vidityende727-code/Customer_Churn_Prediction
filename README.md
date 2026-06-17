# Telco Customer Churn Prediction

A machine learning project to predict customer churn for a telecom company, using the IBM Telco Customer Churn dataset from Kaggle. This is a learning/practice project built to strengthen classification and imbalanced-data handling skills — not a novel research contribution.

## Dataset

- Source: IBM Telco Customer Churn dataset (Kaggle)
- 7,043 customers, 21 features (demographics, account info, services subscribed)
- Target: `Churn` (Yes/No) — whether the customer left the company

## Workflow

1. **Data Cleaning** — `TotalCharges` was loaded as a string column due to 11 blank-space entries (new customers with `tenure = 0`, who hadn't been billed yet). Converted to numeric with `pd.to_numeric(errors='coerce')` and filled with 0, since this reflects a real business state rather than a data error.
2. **Encoding** — Used One-Hot Encoding (`pd.get_dummies`, `drop_first=True`) instead of Label Encoding for categorical features. Most categorical columns here (e.g. `PaymentMethod`, `InternetService`) are nominal with no natural order, so Label Encoding would have wrongly implied a ranking between categories.
3. **Train-Test Split** — 80/20 split with `stratify=y` to preserve the ~73%/27% no-churn/churn ratio in both sets.
4. **Scaling** — `StandardScaler` fit only on training data, then applied to test data, to avoid data leakage.
5. **Models trained:**
   - Logistic Regression
   - Random Forest (default)
   - Random Forest with `class_weight='balanced'`

## Results

| Model | Accuracy | Churn Recall (Class 1) | Churn F1 (Class 1) |
|---|---|---|---|
| Logistic Regression | 80.7% | 0.57 | 0.61 |
| Random Forest (default) | 78.5% | 0.50 | 0.55 |
| Random Forest (balanced) | 76.9% | **0.62** | 0.59 |

![Confusion Matrix Comparison](confusion_matrix_comparison.png)

## Key Takeaway

Logistic Regression had the highest overall accuracy, but Random Forest with class balancing caught more actual churners (higher recall on the churn class), at the cost of more false alarms on loyal customers. This dataset has a ~73/27 class imbalance, so accuracy alone is misleading — a model that simply predicted "No Churn" for everyone would score ~73% accuracy while being useless for the business. For a real retention campaign, the balanced Random Forest's higher recall would likely be preferred, since missing an actual churner (false negative) is more costly than a false alarm.

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

## Note

This is a well-known beginner dataset used widely in Data Science learning resources. It was chosen to practice classification, encoding strategies, and imbalanced-data evaluation — not as an original dataset or novel problem. 