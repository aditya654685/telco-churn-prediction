# 📉 Telco Customer Churn Prediction

A supervised machine learning project that predicts customer churn for a telecom company using the IBM Telco Customer Churn dataset. This project demonstrates the end-to-end ML workflow — from raw data to model comparison — with a strong focus on **feature engineering** and its impact on model performance.

---

## 🎯 Problem Statement

Customer churn (customers leaving a service) is a critical business problem. This project builds classification models to identify customers at risk of churning, enabling proactive retention strategies.

**Type:** Binary Classification (Churn: Yes / No → 1 / 0)

---

## 📁 Project Structure

```
telco-churn-prediction/
│
├── LIVE_Demo.ipynb                        # Main Jupyter notebook (full pipeline)
├── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Dataset (IBM Telco, 7,043 records)
└── README.md
```

---

## 📊 Dataset

- **Source:** [IBM Sample Data – Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Records:** 7,043 customers
- **Features:** 21 columns (demographics, services subscribed, billing info)
- **Target:** `Churn` (Yes / No)
- **Class Distribution:** ~73.5% No Churn (5,174) | ~26.5% Churn (1,869)

---

## 🔧 Tech Stack

| Tool | Purpose |
|---|---|
| Python 3 | Core language |
| Pandas & NumPy | Data manipulation |
| Scikit-learn | ML pipelines, models, evaluation |
| Matplotlib & Seaborn | Visualization |
| Jupyter Notebook | Interactive development |

---

## 🛠️ Workflow

### 1. Data Cleaning
- **`TotalCharges`** column was of `object` dtype — converted to numeric using `pd.to_numeric(errors='coerce')`
- Blank strings were coerced to `NaN` → imputed with **median** (robust to outliers)
- `Churn` column mapped: `Yes → 1`, `No → 0`
- Rows with missing `Churn` values dropped

### 2. Baseline Model (V1 — No Feature Engineering)
- Raw features used as-is
- Sklearn `Pipeline` with `ColumnTransformer`:
  - Numerical features → `StandardScaler`
  - Categorical features → `OneHotEncoder`
- Classifier: **Logistic Regression**
- Train/Test Split: 80/20 with stratification

### 3. Feature Engineering (V2 — Enhanced)

| New Feature | Logic | Hidden Behavior Captured |
|---|---|---|
| `tenure_group` | Binned tenure into 5 ranges (0–1yr, 1–2yr, 2–4yr, 4–5yr, 5+yr) | Customer lifecycle stage |
| `MultipleLines` simplification | Merged `'No phone service'` → `'No'` | Reduce unnecessary categories |
| Internet feature simplification | Merged `'No internet service'` → `'No'` for 6 columns | Remove redundant information |
| `num_add_services` | Count of add-on services subscribed (0–6) | Customer engagement level |
| `monthly_charge_ratio` | `MonthlyCharges / (tenure + 1)` | Spending behavior relative to duration |

### 4. Model Comparison

| Model | Features | Focus |
|---|---|---|
| Logistic Regression (Baseline) | Original features | Overall accuracy |
| Logistic Regression (Enhanced) | + Engineered features | Improved minority class (churn) detection |
| Random Forest (Enhanced) | + Engineered features + Feature importance | Ensemble, non-linear patterns |

### 5. Feature Importance (Random Forest)
Top features visualized using `RandomForestClassifier.feature_importances_` — engineered features like `monthly_charge_ratio`, `num_add_services`, and `tenure_group` ranked among the top predictors.

---

## 📈 Key Results

- Feature engineering improved the model's ability to predict the **minority class (churners)** — evidenced by improved Recall and F1-score for class `1` in the classification report.
- `monthly_charge_ratio` and `num_add_services` emerged as strong signals for churn.
- Random Forest outperformed Logistic Regression on the engineered feature set.

---

## 💡 Key Takeaways

1. **Feature Engineering > Hyperparameter Tuning** — Creating meaningful features had more impact than algorithm selection alone.
2. **Domain Knowledge Matters** — Understanding that "No phone service" and "No" are logically equivalent reduced noise.
3. **Median Imputation is Robust** — Using median over mean protects against outlier distortion in financial columns like `TotalCharges`.
4. **Stratified Splitting is Critical** — With 26% vs 74% class imbalance, stratification ensures both train and test sets reflect the real distribution.

---

## 🚀 How to Run

```bash
# Clone the repository
git clone https://github.com/<your-username>/telco-churn-prediction.git
cd telco-churn-prediction

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn

# Launch Jupyter
jupyter notebook LIVE_Demo.ipynb
```

---

## 📌 Future Improvements

- [ ] Apply SMOTE or class weighting to handle class imbalance more aggressively
- [ ] Tune Random Forest with `GridSearchCV`
- [ ] Try XGBoost / LightGBM for further performance gains
- [ ] Build a simple Streamlit app for interactive churn prediction
- [ ] Add SHAP values for model explainability

---

## 👤 Author

**Aditya**  
B.E. Information Technology | MMCOE, Pune  
[LinkedIn](https://linkedin.com/in/) • [GitHub](https://github.com/)
