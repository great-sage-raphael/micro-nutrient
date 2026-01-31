import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib

# ===============================
# 1. Load dataset
# ===============================
df = pd.read_csv('/Users/vinayakprakash/Documents/files/crop-micronutrient/model/dataset (1).csv')

# ===============================
# 2. Feature Engineering
# ===============================
input_cols = ['N', 'P', 'K', 'ph', 'EC']
target_cols = ['S', 'Cu', 'Fe', 'Mn', 'Zn', 'B']

# One-hot encode crop type
if 'label' in df.columns:
    df = pd.get_dummies(df, columns=['label'], drop_first=False)  # keep all crops
    crop_features = [col for col in df.columns if col.startswith('label_')]
    input_cols += crop_features

# Interaction and ratio features
df['P_K_ratio'] = df['P'] / (df['K'] + 1e-5)
df['N_P_ratio'] = df['N'] / (df['P'] + 1e-5)
df['N_K_ratio'] = df['N'] / (df['K'] + 1e-5)
df['NPK_sum'] = df['N'] + df['P'] + df['K']
df['ph_EC_interaction'] = df['ph'] * df['EC']
input_cols += ['P_K_ratio', 'N_P_ratio', 'N_K_ratio', 'NPK_sum', 'ph_EC_interaction']

# Features and targets
X = df[input_cols]
y = df[target_cols]

# ===============================
# 3. Split dataset
# ===============================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ===============================
# 4. Train Random Forest per nutrient
# ===============================
models = {}
results = {}
log_targets = ['Cu', 'Zn', 'Fe']  # skewed nutrients

for target in target_cols:
    y_train_target = y_train[target].copy()
    y_test_target = y_test[target].copy()

    # Log-transform skewed nutrients
    if target in log_targets:
        y_train_target = np.log1p(y_train_target)
        y_test_target = np.log1p(y_test_target)

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train_target)

    # Predict on test set
    y_pred = model.predict(X_test)
    if target in log_targets:
        y_pred = np.expm1(y_pred)
        y_test_target = np.expm1(y_test_target)

    # Evaluate
    r2 = r2_score(y_test_target, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test_target, y_pred))
    mae = np.mean(np.abs(y_test_target - y_pred))

    models[target] = model
    results[target] = (r2, rmse, mae)

# ===============================
# 5. Print performance
# ===============================
print("Enhanced Random Forest Performance:")
print("-"*60)
print(f"{'Nutrient':<8}{'R² Score':>12}{'RMSE':>12}{'MAE':>12}")
print("-"*60)
for t, (r2, rmse, mae) in results.items():
    print(f"{t:<8}{r2:>12.3f}{rmse:>12.3f}{mae:>12.3f}")
print("-"*60)

# ===============================
# 6. Predict new input safely
# ===============================
# Example input: N=140, P=50, K=200, pH=6.5, EC=0.5, crop=pomegranate
new_data = {
    'N': 140, 'P': 50, 'K': 200, 'ph': 6.5, 'EC': 0.5,
    'label_pomegranate': 1  # set 1 for your crop, 0 for others
}

# Interaction & ratio features
new_data['P_K_ratio'] = new_data['P'] / (new_data['K'] + 1e-5)
new_data['N_P_ratio'] = new_data['N'] / (new_data['P'] + 1e-5)
new_data['N_K_ratio'] = new_data['N'] / (new_data['K'] + 1e-5)
new_data['NPK_sum'] = new_data['N'] + new_data['P'] + new_data['K']
new_data['ph_EC_interaction'] = new_data['ph'] * new_data['EC']

new_input = pd.DataFrame([new_data])

# Fill any missing crop columns with 0
for col in [c for c in input_cols if c.startswith('label_')]:
    if col not in new_input.columns:
        new_input[col] = 0

# Reorder columns to match training
new_input = new_input[input_cols]

# Predict each nutrient
predictions = {}
for target in target_cols:
    model = models[target]
    pred = model.predict(new_input)
    if target in log_targets:
        pred = np.expm1(pred)
    predictions[target] = pred[0]

print("\nPrediction for new input:")
for k, v in predictions.items():
    print(f"{k:<3}: {v:.3f}")

# ===============================
# 7. Save models
# ===============================
for target, model in models.items():
    joblib.dump(model, f"crop_micronutrient_model_{target}.pkl")

print("\n✓ All models saved successfully!")
