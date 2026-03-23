# Annual Rainfall Prediction - India
## Course End Project

**Objective:** Build a machine learning model to predict annual rainfall across Indian states.

**Target:** Achieve R² ≥ 0.90

---

## 📊 Dataset

- **File:** `daily-rainfall-at-state-level 2.csv`
- **Records:** 204,876 daily observations (2009-2024)
- **Columns:** id, date, state_code, state_name, actual, rfs, normal, deviation

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### 2. Run the Notebook
```bash
jupyter notebook workspace_setup.ipynb
```

### 3. Execute All Cells (Ctrl+A then Shift+Enter)

---

## 📝 Project Pipeline

| Step | Task | Output |
|------|------|--------|
| 1 | Load & explore data | Dataset shape, missing values |
| 2 | Clean data | Remove nulls, fill missing values |
| 3 | Aggregate daily → annual | Annual rainfall per state |
| 4 | Remove outliers | Clean dataset (~500 rows) |
| 5 | Create features | 6 engineered features |
| 6 | Train/test split | 80% train, 20% test |
| 7 | Train 2 models | Random Forest, Gradient Boosting |
| 8 | Compare models | Select best model |
| 9 | Visualize results | 4-panel plot |
| 10 | Make predictions | Predict for 3 new regions |
| 11 | Final summary | Project results |

---

## 🎯 Expected Results

- **Best Model:** Gradient Boosting or Random Forest
- **R² Score:** ≥ 0.90 ✓
- **MAE:** ~100-150 mm
- **RMSE:** ~150-200 mm

---

## 📁 Output Files

- `rainfall_results.png` - Visualization with 4 plots
- Console output - All metrics and summaries

---

## 🔧 Models Used

### Random Forest
- 100 estimators
- Max depth: 10
- Random state: 42

### Gradient Boosting
- 100 estimators
- Learning rate: 0.1
- Max depth: 5
- Random state: 42

---

## 📖 Features Created

1. `annual_normal` - Sum of normal rainfall
2. `annual_rfs` - Mean RFS value
3. `annual_deviation` - Mean deviation
4. `rainfall_ratio` - Actual / Normal ratio
5. `year_trend` - Years since 2009
6. `normal_log` - Log of normal rainfall

---

## ✅ Checklist

- [ ] CSV file in `/Users/krish/ML/`
- [ ] Python packages installed
- [ ] Jupyter Notebook installed
- [ ] Notebook runs without errors
- [ ] R² ≥ 0.90 achieved
- [ ] Visualization saved

---

## 📊 Success Criteria

✓ Data loads successfully  
✓ Features created without errors  
✓ Models train successfully  
✓ R² Score ≥ 0.90  
✓ Visualization generated  
✓ Predictions made on new data  

---

**Happy Coding! 🌧️**
