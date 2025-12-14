# =========================
# Crop Micronutrient Prediction
# Random Forest + Feature Engineering
# =========================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

# -------------------------
# 1. Load Dataset
# -------------------------
try:
    df = pd.read_csv("/Users/vinayakprakash/Documents/files/crop-micronutrient/model/dataset (1).csv")
except FileNotFoundError:
    print("Error: File not found.")
    exit()

# -------------------------
# 2. Remove Outliers in Targets
# -------------------------
df = df[(df['Zn'] < 50) & 
        (df['Fe'] < 200) & 
        (df['Cu'] < 50) &
        (df['Mn'] < 200) &
        (df['B'] < 20) &
        (df['S'] < 100)]

# -------------------------
# 3. Feature Engineering
# -------------------------
df['P_Zn_ratio'] = df['P'] / (df['Zn'] + 1e-6)
df['K_ph_interaction'] = df['K'] * df['ph']
df['EC_sq'] = df['EC'] ** 2

# Input features
X = df[['N','P','K','ph','EC','P_Zn_ratio','K_ph_interaction','EC_sq']]

# Targets
y = df[['Zn','Fe','Cu','Mn','B','S']]

# -------------------------
# 4. Train-Test Split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------
# 5. Train Random Forest Multi-Output Model
# -------------------------
rf_model = MultiOutputRegressor(RandomForestRegressor(
    n_estimators=500,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
))

rf_model.fit(X_train, y_train)

# -------------------------
# 6. Predict on Test Set
# -------------------------
y_pred = rf_model.predict(X_test)

# -------------------------
# 7. Evaluation
# -------------------------
r2 = r2_score(y_test, y_pred, multioutput='uniform_average')
mae = mean_absolute_error(y_test, y_pred)

print("\nRandom Forest Model Evaluation:")
print(f"R² Score: {r2:.4f}")
print(f"Mean Absolute Error (MAE): {mae:.4f}")

# -------------------------
# 8. Evaluate Per Micronutrient
# -------------------------
print("\nPer-Micronutrient R²:")
for i, col in enumerate(y.columns):
    print(f"{col}: R² = {r2_score(y_test[col], y_pred[:, i]):.4f}")

# -------------------------
# 9. Save Model
# -------------------------
joblib.dump(rf_model, "soil_model_rf.pkl")
print("\nModel saved as 'soil_model_rf.pkl'")
