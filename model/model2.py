import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# 1. Load the dataset
df = pd.read_csv('/Users/vinayakprakash/Documents/files/crop-micronutrient/model/dataset (1).csv')

# 2. Enhanced Data Preprocessing
input_cols = ['N', 'P', 'K', 'ph', 'EC']
target_cols = ['S', 'Cu', 'Fe', 'Mn', 'Zn', 'B']

# Remove extreme outliers (you can adjust these thresholds)
df_clean = df[
    (df['S'] < 10) & 
    (df['Cu'] < 50) &  # Add outlier removal for other targets
    (df['Fe'] < 500) &
    (df['Zn'] < 200)
].copy()

# Feature Engineering: Add interaction terms
df_clean['N_P_ratio'] = df_clean['N'] / (df_clean['P'] + 1)  # +1 to avoid division by zero
df_clean['N_K_ratio'] = df_clean['N'] / (df_clean['K'] + 1)
df_clean['P_K_ratio'] = df_clean['P'] / (df_clean['K'] + 1)
df_clean['NPK_sum'] = df_clean['N'] + df_clean['P'] + df_clean['K']
df_clean['ph_EC_interaction'] = df_clean['ph'] * df_clean['EC']

# Updated feature list
enhanced_input_cols = input_cols + ['N_P_ratio', 'N_K_ratio', 'P_K_ratio', 'NPK_sum', 'ph_EC_interaction']

X = df_clean[enhanced_input_cols]
y = df_clean[target_cols]

# 3. Feature Scaling (important for some models)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=enhanced_input_cols, index=X.index)

# 4. Split the data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 5. Train Multiple Models for Comparison
print("Training models...\n")

# Model 1: Enhanced Random Forest
rf_model = MultiOutputRegressor(
    RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
)
rf_model.fit(X_train, y_train)

# Model 2: Gradient Boosting (often performs better)
gb_model = MultiOutputRegressor(
    GradientBoostingRegressor(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.1,
        random_state=42
    )
)
gb_model.fit(X_train, y_train)

# 6. Evaluate Both Models
def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    print(f"\n{model_name} Performance:")
    print("-" * 60)
    print(f"{'Nutrient':<10} {'R² Score':<12} {'RMSE':<12} {'MAE':<12}")
    print("-" * 60)
    
    for i, col in enumerate(target_cols):
        r2 = r2_score(y_test[col], y_pred[:, i])
        rmse = np.sqrt(mean_squared_error(y_test[col], y_pred[:, i]))
        mae = mean_absolute_error(y_test[col], y_pred[:, i])
        print(f"{col:<10} {r2:>10.3f}  {rmse:>10.3f}  {mae:>10.3f}")
    
    avg_r2 = np.mean([r2_score(y_test[col], y_pred[:, i]) for i, col in enumerate(target_cols)])
    print("-" * 60)
    print(f"{'Average':<10} {avg_r2:>10.3f}")
    return y_pred

# Evaluate both models
rf_pred = evaluate_model(rf_model, X_test, y_test, "Enhanced Random Forest")
gb_pred = evaluate_model(gb_model, X_test, y_test, "Gradient Boosting")

# 7. Make Predictions with New Data
print("\n" + "="*60)
print("PREDICTION FOR NEW INPUT")
print("="*60)

# Original input
new_input_raw = pd.DataFrame([[140, 50, 200, 6.5, 0.5]], columns=input_cols)

# Add engineered features
new_input_raw['N_P_ratio'] = new_input_raw['N'] / (new_input_raw['P'] + 1)
new_input_raw['N_K_ratio'] = new_input_raw['N'] / (new_input_raw['K'] + 1)
new_input_raw['P_K_ratio'] = new_input_raw['P'] / (new_input_raw['K'] + 1)
new_input_raw['NPK_sum'] = new_input_raw['N'] + new_input_raw['P'] + new_input_raw['K']
new_input_raw['ph_EC_interaction'] = new_input_raw['ph'] * new_input_raw['EC']

# Scale the features
new_input_scaled = scaler.transform(new_input_raw[enhanced_input_cols])

# Predictions from both models
rf_prediction = rf_model.predict(new_input_scaled)
gb_prediction = gb_model.predict(new_input_scaled)

print("\nInput: N=140, P=50, K=200, pH=6.5, EC=0.5\n")
print(f"{'Nutrient':<10} {'RF Prediction':<18} {'GB Prediction':<18}")
print("-" * 50)
for i, col in enumerate(target_cols):
    print(f"{col:<10} {rf_prediction[0][i]:>16.2f}  {gb_prediction[0][i]:>16.2f}")

# 8. Feature Importance Analysis
print("\n" + "="*60)
print("TOP 5 MOST IMPORTANT FEATURES")
print("="*60)

# Get feature importances from the first estimator (for first target)
feature_importance = rf_model.estimators_[0].feature_importances_
feature_names = enhanced_input_cols
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': feature_importance
}).sort_values('Importance', ascending=False)

print(importance_df.head(10).to_string(index=False))

# 9. Save the best model (optional)
import joblib
best_model = gb_model  # Choose based on performance
joblib.dump(best_model, 'crop_micronutrient_model.pkl')
joblib.dump(scaler, 'feature_scaler.pkl')
print("\n✓ Model and scaler saved successfully!")
print("  - crop_micronutrient_model.pkl")
print("  - feature_scaler.pkl")