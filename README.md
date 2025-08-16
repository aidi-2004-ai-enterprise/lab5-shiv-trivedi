# Lab 5 — Model Implementation & Evaluation 🤖

**Goal:** Train, tune, compare, explain, and sanity-check bankruptcy classifiers on `data.csv` using a clean, reproducible pipeline.

---

## 📁 Repository Layout

```
project_root/
├── training_pipeline.py
├── training_pipeline.ipynb
├── requirements.txt
├── data.csv
└── trained_models/
    ├── logreg_model.joblib
    ├── random_forest_model.joblib
    └── xgboost_model.joblib
```

---

## 🔄 What the Pipeline Does

1. **Data Loading:** Loads `data.csv` (Bankrupt? is the target)
2. **EDA Snapshots:** Class balance, histograms, compact correlation heatmap
3. **Preprocessing:** Median impute for all, scaling only for Logistic Regression, stratified train/test split
4. **Imbalance Handling:** SMOTE (LR), class weights (RF), scale_pos_weight (XGB)
5. **Feature Selection:** XGBoost importance → keep strongest; drop |ρ|>0.90 pairs
6. **Hyperparameter Tuning:** RandomizedSearchCV with stratified CV
7. **Model Training:** Trains tuned models and saves them to `trained_models/`
8. **Evaluation:** ROC curves + AUC, calibration curves + Brier, F1 table
9. **Explainability:** SHAP summary plots for the best model
10. **Drift Detection:** PSI check (train vs test) with guidance

---

## 🧩 Pipeline Components

### 1) Exploratory Data Analysis (EDA)
- Confirms rare positives; informs CV and metrics
- Histograms reveal long tails (tree-friendly)
- Correlation pockets visible → simple correlation filter
- Snapshot only; avoid overfitting to EDA

### 2) Data Preprocessing
- Median imputation across features
- Scale only Logistic Regression
- Stratified 80/20 split to preserve rarity
- No leakage: fit transforms on train only

### 3) Feature Selection
- XGBoost importance to rank signals quickly
- Keep strongest slice; fallback to top-N if tiny
- Drop |ρ|>0.90 pair mates to reduce redundancy
- Use same kept set for all models for fairness

### 4) Hyperparameter Tuning
- RandomizedSearchCV + StratifiedKFold (fast/steady)
- Compact grids on impactful parameters only
- Scoring = ROC-AUC (threshold-free, stable)
- Best params + CV score printed

### 5) Model Training
- Pipelines: LR(+SMOTE), RF(weighted), XGB(scale_pos_weight)
- 5-fold stratified CV check on train
- Fit tuned models on full train
- Save pipelines to `trained_models/`

### 6) Evaluation & Comparison
- ROC (train vs test) to spot over/underfit
- Calibration curves + Brier for probability quality
- F1 at 0.5 for a single, readable score
- Comparison table summarizes train/test metrics

### 7) SHAP Analysis (Best Model)
- Bar = global importance; beeswarm = direction
- Prints top-10 mean |SHAP| for narration
- Supports audit-friendly explanations
- Uses model's preprocessed features

### 8) PSI Analysis (Drift Detection)
- PSI train vs test for selected features
- Thresholds: 0.10 watch, 0.20 action
- Prints mean PSI + top drifted features
- Suggests retrain/monitor if thresholds crossed

---

## 📤 Expected Outputs

### Visual Outputs (On Screen)
- EDA charts
- Per-model ROC curves (train vs test)
- Per-model calibration curves (train vs test + Brier)
- SHAP summary plots
- PSI bar chart

### Console Outputs
- Selected feature count
- Tuning best params + CV scores
- Cross-validated ROC-AUC
- Model comparison table
- PSI summary

### Saved Models 💾
- `trained_models/logreg_model.joblib`
- `trained_models/random_forest_model.joblib`
- `trained_models/xgboost_model.joblib`

---

## ❓ Key Questions & Answers

### 1) Main Challenges & Solutions 🚧

| Challenge | Solution |
|-----------|----------|
| **Rare positives** | SMOTE/weights/scale_pos_weight so each model sees enough minority signal |
| **Outliers & correlated ratios** | Tree methods plus simple correlation filter to stabilize learning |
| **Limited tuning time** | Compact RandomizedSearchCV with stratified folds |
| **Probability trust** | Calibration curves + Brier, not just AUC |

### 2) How Earlier Research Influenced Implementation 📚

The research drove the exact choices on:
- **Models:** Logistic Regression, Random Forest, XGBoost
- **Preprocessing:** Minimal scaling approach
- **Imbalance handling:** Model-specific techniques per algorithm
- **Feature selection:** Simple but effective correlation filtering
- **Validation:** Stratified CV methodology
- **Metrics:** ROC-AUC, Brier, F1 combination
- **Monitoring:** PSI for stability detection
- **Explainability:** SHAP for interpretable results

### 3) Recommended Model for Deployment ⭐

**XGBoost** is the recommended choice because:

- **Performance:** Strongest test AUC in tabular financial ratios
- **Robustness:** Handles imbalance and outliers effectively
- **Explainability:** Pairs cleanly with SHAP for clear feature-level explanations
- **Monitoring:** Keep PSI monitoring active and retrain when key features exceed 0.20 PSI

---
