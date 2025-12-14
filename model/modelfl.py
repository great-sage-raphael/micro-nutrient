import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load the dataset
# Ensure 'dataset (1).csv' is in the same directory as your script
df = pd.read_csv('/Users/vinayakprakash/Documents/files/crop-micronutrient/model/dataset (1).csv')

# 2. Data Preprocessing
# Note: 'moisture' was not found in the file, so we use the available inputs.
input_cols = ['N', 'P', 'K', 'ph', 'EC']
target_cols = ['S', 'Cu', 'Fe', 'Mn', 'Zn', 'B']

# Handling Outliers: Removing extreme values in 'S' improves model accuracy significantly
# You can adjust or remove this threshold based on your domain knowledge
df_clean = df[df['S'] < 10].copy()

X = df_clean[input_cols]
y = df_clean[target_cols]

# 3. Split the data into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Initialize and Train the Model
# We use a Random Forest Regressor wrapped in MultiOutputRegressor
model = MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42))
model.fit(X_train, y_train)

# 5. Evaluate the Model
y_pred = model.predict(X_test)
print("Model Performance (R2 Score):")
for i, col in enumerate(target_cols):
    r2 = r2_score(y_test[col], y_pred[:, i])
    print(f"{col}: {r2:.2f}")

# 6. Make a Prediction on New Data
# Example Input: N=140, P=50, K=200, ph=6.5, EC=0.5
new_input = pd.DataFrame([[140, 50, 200, 6.5, 0.5]], columns=input_cols)
prediction = model.predict(new_input)

print("\nPrediction for new input:")
pred_df = pd.DataFrame(prediction, columns=target_cols)
print(pred_df)