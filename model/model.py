import pandas as pd
import joblib
from sklearn.tree import DecisionTreeRegressor  # Changed model
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
# 1. Load data
try:
    df=pd.read_csv('/Users/vinayakprakash/Documents/files/crop-micronutrient/model/dataset (1).csv')
except FileNotFoundError:
    print("Error: File not found.")
    exit()

# Inputs & Targets
X = df[['N', 'P', 'K', 'ph', 'EC']]
y = df[['Zn', 'Fe', 'Cu', 'Mn', 'B', 'S']]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Train Model (Switched to Decision Tree)
print("Training Decision Tree model...")

# Decision Trees can handle multi-output natively, usually no need for MultiOutputRegressor wrapper
# but we keep it simple.
model = DecisionTreeRegressor(random_state=42)
model.fit(X_train, y_train)

# 3. Predict & Evaluate
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred, multioutput='uniform_average')
mae = mean_absolute_error(y_test, y_pred)

print("\nModel Evaluation (Decision Tree):")
print(f"R² Score: {r2:.4f} (Positive score is much better!)")
print(f"Mean Absolute Error (MAE): {mae:.4f}")

# 4. Save
joblib.dump(model, 'soil_model_dt.pkl')
print("Model saved as 'soil_model_dt.pkl'")