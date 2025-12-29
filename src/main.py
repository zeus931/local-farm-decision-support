import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# Load dataset
data = pd.read_csv("data/farm_data.csv")

print("Dataset loaded successfully")
print(data.head())

# Separate input features and target
X = data.drop("yield_tons", axis=1)
y = data["yield_tons"]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train the model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train_scaled, y_train)

print("Model trained successfully")

# Evaluate model
predictions = model.predict(X_test_scaled)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print(f"Model RMSE: {rmse:.2f} tons")

print("\nEnter farm conditions:")

rainfall = float(input("Rainfall (mm): "))
temperature = float(input("Temperature (°C): "))
fertilizer = float(input("Fertilizer (kg): "))
soil_ph = float(input("Soil pH: "))

input_data = np.array([[rainfall, temperature, fertilizer, soil_ph]])
input_scaled = scaler.transform(input_data)

predicted_yield = model.predict(input_scaled)[0]

# Risk classification
if predicted_yield < 3:
    risk = "HIGH RISK"
elif predicted_yield < 4:
    risk = "MEDIUM RISK"
else:
    risk = "LOW RISK"

print("\n--- Prediction Result ---")
print(f"Expected Yield: {predicted_yield:.2f} tons")
print(f"Risk Level: {risk}")
