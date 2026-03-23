import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings; warnings.filterwarnings('ignore')

print("=" * 60)
print("🌧️  Annual Rainfall Prediction - India")
print("=" * 60)

# 1. Load & Clean
df = pd.read_csv('daily-rainfall-at-state-level 2.csv')
df = df.dropna(subset=['actual'])
df['date'] = pd.to_datetime(df['date'])
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month
for col in ['normal', 'rfs', 'deviation']:
    df[col] = df[col].fillna(df[col].median())
print(f"✓ Loaded {len(df)} rows")

# 2. Aggregate to annual per state + engineer features
annual = df.groupby(['year', 'state_name']).agg(
    actual_sum=('actual', 'sum'),
    normal_sum=('normal', 'sum'),
    rfs_mean=('rfs', 'mean'),
    rfs_std=('rfs', 'std'),
    dev_mean=('deviation', 'mean'),
    dev_std=('deviation', 'std'),
    rainy_days=('actual', lambda x: (x > 0).sum()),
    max_daily=('actual', 'max'),
).reset_index()

annual['ratio'] = annual['actual_sum'] / (annual['normal_sum'] + 1)
annual['normal_log'] = np.log1p(annual['normal_sum'])
annual['intensity'] = annual['actual_sum'] / (annual['rainy_days'] + 1)

# Remove outliers (IQR)
Q1, Q3 = annual['actual_sum'].quantile([0.25, 0.75])
IQR = Q3 - Q1
annual = annual[(annual['actual_sum'] >= Q1 - 1.5 * IQR) & (annual['actual_sum'] <= Q3 + 1.5 * IQR)]
print(f"✓ Annual samples: {len(annual)}")

# 3. Train model
features = ['normal_sum', 'rfs_mean', 'rfs_std', 'dev_mean', 'dev_std',
            'rainy_days', 'max_daily', 'ratio', 'normal_log', 'intensity']

X = annual[features]
y = annual['actual_sum']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = GradientBoostingRegressor(
    n_estimators=300, learning_rate=0.08, max_depth=5,
    subsample=0.8, min_samples_split=5, random_state=42
)
model.fit(X_train, y_train)

pred = model.predict(X_test)
r2 = r2_score(y_test, pred)
mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))

print(f"\n✅ R² Score : {r2:.4f}")
print(f"   MAE      : {mae:.2f} mm")
print(f"   RMSE     : {rmse:.2f} mm")
print(f"{'🎯 Target achieved!' if r2 >= 0.92 else '⚠️ Below target'}")

# 4. Visualize
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle(f'Rainfall Prediction — R² = {r2:.4f}', fontsize=14, fontweight='bold')

axes[0].scatter(y_test, pred, alpha=0.5, s=40, c='steelblue', edgecolors='k', lw=0.3)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[0].set(xlabel='Actual (mm)', ylabel='Predicted (mm)', title='Actual vs Predicted')
axes[0].grid(alpha=0.3)

axes[1].scatter(pred, y_test - pred, alpha=0.5, s=40, c='coral', edgecolors='k', lw=0.3)
axes[1].axhline(0, color='r', ls='--', lw=2)
axes[1].set(xlabel='Predicted (mm)', ylabel='Residual (mm)', title='Residuals')
axes[1].grid(alpha=0.3)

imp = pd.Series(model.feature_importances_, index=features).sort_values()
imp.plot.barh(ax=axes[2], color=plt.cm.viridis(np.linspace(0, 1, len(imp))), edgecolor='k')
axes[2].set(xlabel='Importance', title='Feature Importance')
axes[2].grid(alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('rainfall_results.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n📊 Saved: rainfall_results.png")
print("=" * 60)
print("✅ Done!")
print("=" * 60)
