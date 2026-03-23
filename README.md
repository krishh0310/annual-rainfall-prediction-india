# 🌧️ Annual Rainfall Prediction - India

**Objective:** Build a machine learning model to predict annual rainfall across Indian states.

**Target:** Achieve R² ≥ 0.92

---

## 📊 Dataset

- **File:** `daily-rainfall-at-state-level 2.csv`
- **Records:** 204,876 daily observations (2009–2024)
- **Columns:** id, date, state_code, state_name, actual, rfs, normal, deviation

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Pipeline (Terminal)
```bash
python run_pipeline.py
```

### 3. Or Run the Notebook
```bash
jupyter notebook workspace_setup.ipynb
```

---

## 📝 Project Pipeline

| Step | Task | Output |
|------|------|--------|
| 1 | Load & clean data | Remove nulls, fill missing values |
| 2 | Aggregate daily → annual per state | ~500 annual samples |
| 3 | Engineer 10 features | Ratios, log transforms, intensity |
| 4 | Remove outliers (IQR) | Clean dataset |
| 5 | Train/test split (80/20) | Training & test sets |
| 6 | Train Gradient Boosting model | Tuned regressor |
| 7 | Evaluate & visualize | R², MAE, RMSE + 3 plots |

---

## 🔧 Model

**Gradient Boosting Regressor**
- 300 estimators
- Learning rate: 0.08
- Max depth: 5
- Subsample: 0.8
- Random state: 42

---

## 📖 Features (10)

| # | Feature | Description |
|---|---------|-------------|
| 1 | `normal_sum` | Sum of normal rainfall per year |
| 2 | `rfs_mean` | Mean RFS value |
| 3 | `rfs_std` | Std deviation of RFS |
| 4 | `dev_mean` | Mean deviation |
| 5 | `dev_std` | Std deviation of deviation |
| 6 | `rainy_days` | Count of days with rainfall > 0 |
| 7 | `max_daily` | Maximum daily rainfall |
| 8 | `ratio` | Actual / Normal rainfall ratio |
| 9 | `normal_log` | Log of normal rainfall sum |
| 10 | `intensity` | Actual rainfall / Rainy days |

---

## 🎯 Expected Results

- **R² Score:** 0.9893 (98.93%) ✅
- **MAE:** ~45 mm
- **RMSE:** ~76 mm

---

## 📁 Output Files

- `rainfall_results.png` — 3-panel plot (Actual vs Predicted, Residuals, Feature Importance)

---

## 📁 Project Structure

```
ML/
├── daily-rainfall-at-state-level 2.csv   # Dataset
├── run_pipeline.py                        # Python script (standalone)
├── workspace_setup.ipynb                  # Jupyter Notebook
├── rainfall_results.png                   # Output visualization
├── requirements.txt                       # Dependencies
├── README.md                              # This file
└── QUICKSTART.md                          # Quick start guide
```

---

**Happy Coding! 🌧️**
