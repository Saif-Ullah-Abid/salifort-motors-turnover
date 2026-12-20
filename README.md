# Salifort Motors — Employee Turnover Prediction

End-to-end machine learning capstone project for the **Google Advanced Data Analytics Professional Certificate** (Coursera).

## Business Problem
Salifort Motors' HR department wants to understand **why employees leave** and build a predictive model to identify staff at risk of turnover before they resign.

## Dataset
- **Source:** `HR_capstone_dataset.csv` (14,999 employee records, 10 features)
- **Target variable:** `left` (`1` = left the company, `0` = stayed)
- **Cleaning:** Standardized column names to `snake_case`, fixed typo (`average_montly_hours` → `average_monthly_hours`), and removed duplicate rows.

## Methodology (PACE Framework)
1. **Plan:** Defined classification problem and success metrics (ROC-AUC, F1, Precision, Recall).
2. **Analyze:** Explored distributions of satisfaction, workload, project count, salary, and department turnover; generated correlation heatmap and visual diagnostics.
3. **Construct:** Engineered an `overworked` feature (`> 175` monthly hours), encoded categorical features, and trained four models with 4-fold `GridSearchCV`:
   - Logistic Regression (baseline)
   - Decision Tree
   - Random Forest
   - XGBoost
4. **Execute:** Evaluated models on a stratified 25% hold-out test set, generated confusion matrices and feature importance plots, and translated findings into HR recommendations.

## How to Run
```bash
pip install -r requirements.txt
# Place HR_capstone_dataset.csv inside data/
python salifort_motors_capstone.py
```

Running the script prints the test-set comparison table and saves all charts into `figures/`.

## Model Results
## Model Results (Test Set: 2,998 Employees)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | 0.9827 | 0.9646 | **0.9297** | 0.9468 | **0.9847** |
| **Random Forest** | **0.9847** | **0.9913** | 0.9157 | **0.9520** | 0.9803 |
| **Decision Tree** | 0.9840 | 0.9747 | 0.9277 | 0.9506 | 0.9759 |
| **Logistic Regression** | 0.8486 | 0.6048 | 0.2550 | 0.3588 | 0.8540 |

**Best Model (`XGBoost` by ROC-AUC):**
- **Stayed (`0`, n = 2,500):** Precision 0.99 · Recall 0.99 · F1 0.99
- **Left (`1`, n = 498):** Precision 0.96 · Recall 0.93 · F1 0.95

## Key Recommendations for HR
- **Cap project load:** Investigate employees assigned to 6–7 projects, as extreme project volume correlates strongly with turnover.
- **Promote or reward tenured staff:** Evaluate high-performing employees with 4+ years of tenure who have not been promoted recently.
- **Rebalance working hours:** Monitor employees consistently logging over ~175–200 hours per month to prevent burnout.
- **Separate performance evaluations from overtime:** Avoid penalizing employees who maintain strong output within normal working hours.

## Tech Stack
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost
