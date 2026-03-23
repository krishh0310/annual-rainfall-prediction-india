# 🚀 Quick Start - Annual Rainfall Prediction

## ⚡ 3 Steps to Run

### Step 1: Install Packages
```bash
pip install -r requirements.txt
```

### Step 2: Open Notebook
```bash
jupyter notebook workspace_setup.ipynb
```

### Step 3: Run All Cells
Press `Ctrl+A` then `Shift+Enter` to execute all cells.

---

## ✅ What Happens

1. **Data Loading** - Reads CSV with 204,876 records
2. **Data Cleaning** - Removes nulls, fills missing values
3. **Feature Creation** - Engineers 10 features from rainfall data
4. **Outlier Removal** - IQR-based outlier filtering
5. **Model Training** - Trains Gradient Boosting Regressor
6. **Visualization** - Generates 3-plot analysis (Actual vs Predicted, Residuals, Feature Importance)

---

## 📊 Output

- `rainfall_results.png` - Model performance charts
- Console summary with metrics

---

## 🎯 Target

- R² Score: **0.9893 (98.93%)** ✅
- MAE: **~45 mm**
- RMSE: **~76 mm**

---

## 💡 Key Concepts

| Concept | Explanation |
|---------|-------------|
| **R² Score** | How well model fits data (0-1, higher is better) |
| **MAE** | Average prediction error in mm |
| **RMSE** | Root mean squared error (penalizes large errors) |
| **Train/Test** | 80% for training, 20% for testing |
| **Features** | 10 engineered input variables used by model |

---

**Ready? Run the notebook! 🌧️**
