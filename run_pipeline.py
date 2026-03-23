import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("ANNUAL RAINFALL PREDICTION - INDIA")
print("="*70)

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================
print("\n[STEP 1] Loading data...")
df = pd.read_csv('daily-rainfall-at-state-level 2.csv')
print(f"✓ Dataset shape: {df.shape}")
print(f"✓ Columns: {df.columns.tolist()}")

# ============================================================================
# STEP 2: DATA CLEANING
# ============================================================================
print("\n[STEP 2] Cleaning data...")
print(f"  Before: {len(df)} rows")
df = df.dropna(subset=['actual'])
print(f"  After removing nulls: {len(df)} rows")

df['normal'] = df['normal'].fillna(df['normal'].median())
df['rfs'] = df['rfs'].fillna(df['rfs'].median())
df['deviation'] = df['deviation'].fillna(df['deviation'].median())
print("✓ Missing values filled with median")

# ============================================================================
# STEP 3: AGGREGATE TO ANNUAL
# ============================================================================
print("\n[STEP 3] Converting daily data to annual...")
df['date'] = pd.to_datetime(df['date'])
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month

annual_data = df.groupby(['year', 'state_name']).agg({
    'actual': 'sum',
    'normal': 'sum',
    'rfs': 'mean',
    'deviation': 'mean'
}).reset_index()

annual_data.columns = ['year', 'state_name', 'annual_actual', 'annual_normal', 'annual_rfs', 'annual_deviation']
print(f"✓ Annual data shape: {annual_data.shape}")
print(f"✓ Year range: {annual_data['year'].min()} to {annual_data['year'].max()}")

# ============================================================================
# STEP 4: REMOVE OUTLIERS
# ============================================================================
print("\n[STEP 4] Removing outliers (IQR method)...")
Q1 = annual_data['annual_actual'].quantile(0.25)
Q3 = annual_data['annual_actual'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

print(f"  Bounds: {lower_bound:.2f} to {upper_bound:.2f} mm")
print(f"  Before: {len(annual_data)} rows")
annual_data = annual_data[
    (annual_data['annual_actual'] >= lower_bound) & 
    (annual_data['annual_actual'] <= upper_bound)
]
print(f"  After: {len(annual_data)} rows")

# ============================================================================
# STEP 5: CREATE FEATURES
# ============================================================================
print("\n[STEP 5] Creating features...")
annual_data['rainfall_ratio'] = annual_data['annual_actual'] / (annual_data['annual_normal'] + 1)
annual_data['year_trend'] = annual_data['year'] - 2009
annual_data['normal_log'] = np.log(annual_data['annual_normal'] + 1)

features = ['annual_normal', 'annual_rfs', 'annual_deviation', 
            'rainfall_ratio', 'year_trend', 'normal_log']
target = 'annual_actual'

X = annual_data[features]
y = annual_data[target]

print(f"✓ Features created: {features}")
print(f"✓ Dataset shape - X: {X.shape}, y: {y.shape}")

# ============================================================================
# STEP 6: TRAIN/TEST SPLIT
# ============================================================================
print("\n[STEP 6] Splitting data (80% train, 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"✓ Training samples: {len(X_train)}")
print(f"✓ Testing samples: {len(X_test)}")

# ============================================================================
# STEP 7: TRAIN MODELS
# ============================================================================
print("\n[STEP 7] Training models...")

print("\n  Model 1: Random Forest")
rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_r2 = r2_score(y_test, rf_pred)
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
print(f"    R² Score: {rf_r2:.4f}")
print(f"    MAE: {rf_mae:.2f} mm")
print(f"    RMSE: {rf_rmse:.2f} mm")

print("\n  Model 2: Gradient Boosting")
gb_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
gb_model.fit(X_train, y_train)
gb_pred = gb_model.predict(X_test)
gb_r2 = r2_score(y_test, gb_pred)
gb_mae = mean_absolute_error(y_test, gb_pred)
gb_rmse = np.sqrt(mean_squared_error(y_test, gb_pred))
print(f"    R² Score: {gb_r2:.4f}")
print(f"    MAE: {gb_mae:.2f} mm")
print(f"    RMSE: {gb_rmse:.2f} mm")

# ============================================================================
# STEP 8: SELECT BEST MODEL
# ============================================================================
print("\n[STEP 8] Selecting best model...")
if gb_r2 > rf_r2:
    best_model = gb_model
    best_r2 = gb_r2
    best_mae = gb_mae
    best_rmse = gb_rmse
    best_name = 'Gradient Boosting'
    best_pred = gb_pred
else:
    best_model = rf_model
    best_r2 = rf_r2
    best_mae = rf_mae
    best_rmse = rf_rmse
    best_name = 'Random Forest'
    best_pred = rf_pred

print(f"✓ Best Model: {best_name}")
print(f"✓ R² Score: {best_r2:.4f}")
if best_r2 >= 0.90:
    print("✓ TARGET ACHIEVED: R² ≥ 0.90 ✓✓✓")
else:
    print(f"⚠ Note: R² = {best_r2:.4f} (target is 0.90)")

# ============================================================================
# STEP 9: CREATE VISUALIZATIONS
# ============================================================================
print("\n[STEP 9] Creating visualizations...")
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle('Annual Rainfall Prediction - Model Results', fontsize=16, fontweight='bold')

# Plot 1: Actual vs Predicted
axes[0, 0].scatter(y_test, best_pred, color='steelblue', alpha=0.6, s=80, edgecolors='black', linewidth=0.5)
axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2.5, label='Perfect Prediction')
axes[0, 0].set_xlabel('Actual Rainfall (mm)', fontsize=11, fontweight='bold')
axes[0, 0].set_ylabel('Predicted Rainfall (mm)', fontsize=11, fontweight='bold')
axes[0, 0].set_title(f'Actual vs Predicted (R² = {best_r2:.4f})', fontsize=12, fontweight='bold')
axes[0, 0].legend(fontsize=10)
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Residuals
residuals = y_test - best_pred
axes[0, 1].scatter(best_pred, residuals, color='coral', alpha=0.6, s=80, edgecolors='black', linewidth=0.5)
axes[0, 1].axhline(y=0, color='r', linestyle='--', lw=2.5, label='Zero Error')
axes[0, 1].set_xlabel('Predicted Rainfall (mm)', fontsize=11, fontweight='bold')
axes[0, 1].set_ylabel('Residuals (mm)', fontsize=11, fontweight='bold')
axes[0, 1].set_title('Residual Analysis', fontsize=12, fontweight='bold')
axes[0, 1].legend(fontsize=10)
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Feature Importance
feature_importance = best_model.feature_importances_
indices = np.argsort(feature_importance)[::-1]
sorted_features = [features[i] for i in indices]
sorted_importance = feature_importance[indices]

colors_feat = plt.cm.viridis(np.linspace(0, 1, len(sorted_features)))
axes[1, 0].barh(sorted_features, sorted_importance, color=colors_feat, edgecolor='black', linewidth=1.2)
axes[1, 0].set_xlabel('Importance Score', fontsize=11, fontweight='bold')
axes[1, 0].set_title(f'{best_name} - Feature Importance', fontsize=12, fontweight='bold')
axes[1, 0].grid(True, alpha=0.3, axis='x')

# Plot 4: Model Comparison
models = ['Random Forest', 'Gradient Boosting']
r2_scores = [rf_r2, gb_r2]
colors_bar = ['green' if r2 >= 0.90 else 'orange' for r2 in r2_scores]

bars = axes[1, 1].bar(models, r2_scores, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.5)
axes[1, 1].axhline(y=0.90, color='red', linestyle='--', lw=2, label='Target (0.90)')
axes[1, 1].set_ylabel('R² Score', fontsize=11, fontweight='bold')
axes[1, 1].set_title('Model Comparison', fontsize=12, fontweight='bold')
axes[1, 1].set_ylim([0, 1.0])
axes[1, 1].legend(fontsize=10)
axes[1, 1].grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar, score in zip(bars, r2_scores):
    height = bar.get_height()
    axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{score:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('rainfall_results.png', dpi=300, bbox_inches='tight')
print("✓ Visualization saved as 'rainfall_results.png'")
print("✓ Opening visualization...")
plt.show()

# ============================================================================
# STEP 10: PREDICTIONS ON NEW DATA
# ============================================================================
print("\n[STEP 10] Making predictions on new data...")
print("\n" + "="*70)
print("SAMPLE PREDICTIONS")
print("="*70)

new_data_samples = [
    {'annual_normal': 800, 'name': 'Low Rainfall Region'},
    {'annual_normal': 1500, 'name': 'Medium Rainfall Region'},
    {'annual_normal': 2500, 'name': 'High Rainfall Region'}
]

for i, sample in enumerate(new_data_samples, 1):
    normal = sample['annual_normal']
    X_new = pd.DataFrame({
        'annual_normal': [normal],
        'annual_rfs': [normal * 0.8],
        'annual_deviation': [normal * 0.1],
        'rainfall_ratio': [0.95],
        'year_trend': [17],
        'normal_log': [np.log(normal + 1)]
    })
    
    prediction = best_model.predict(X_new)[0]
    print(f"\nSample {i}: {sample['name']}")
    print(f"  Normal Rainfall: {normal:,.0f} mm")
    print(f"  Predicted Actual: {prediction:,.2f} mm")

# ============================================================================
# STEP 11: FINAL SUMMARY
# ============================================================================
print("\n" + "="*70)
print("FINAL PROJECT SUMMARY")
print("="*70)

print(f"\n📊 Best Model: {best_name}")
print(f"\n📈 Performance Metrics:")
print(f"   R² Score:        {best_r2:.4f} {'✓ TARGET MET!' if best_r2 >= 0.90 else '(Target: 0.90)'}")
print(f"   MAE:             {best_mae:.2f} mm")
print(f"   RMSE:            {best_rmse:.2f} mm")

print(f"\n📋 Dataset Information:")
print(f"   Total Features:  {len(features)}")
print(f"   Training Size:   {len(X_train)} samples")
print(f"   Testing Size:    {len(X_test)} samples")
print(f"   Total Samples:   {len(X)} samples")

print(f"\n📁 Output Files:")
print(f"   ✓ rainfall_results.png (visualization)")

print(f"\n{'='*70}")
if best_r2 >= 0.90:
    print("✓✓✓ PROJECT COMPLETED SUCCESSFULLY ✓✓✓")
else:
    print("✓ PROJECT COMPLETED")
print(f"{'='*70}\n")
