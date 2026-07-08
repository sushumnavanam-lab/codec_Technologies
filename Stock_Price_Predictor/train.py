import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("dataset/AAPL_stock_2015_2025.csv")

# Remove first row (contains AAPL text)
data = data.iloc[1:].reset_index(drop=True)

# Convert Date column
data["Date"] = pd.to_datetime(data["Date"])

# Convert columns to numeric
columns = ["Open", "High", "Low", "Close", "Volume"]

for col in columns:
    data[col] = pd.to_numeric(data[col], errors="coerce")

# Remove missing values
data.dropna(inplace=True)

# -----------------------------
# Features and Target
# -----------------------------
X = data[["Open", "High", "Low", "Volume"]]
y = data["Close"]

# -----------------------------
# Split Dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Train Model
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# Prediction
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("\n========== MODEL EVALUATION ==========")
print(f"R² Score                : {r2:.4f}")
print(f"Mean Absolute Error     : {mae:.4f}")
print(f"Mean Squared Error      : {mse:.4f}")
print(f"Root Mean Squared Error : {rmse:.4f}")

# -----------------------------
# Save Model
# -----------------------------
joblib.dump(model, "models/stock_price_model.pkl")
print("\nModel saved successfully!")

# -----------------------------
# Feature Coefficients
# -----------------------------
print("\n========== FEATURE COEFFICIENTS ==========")

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print(feature_importance)

# -----------------------------
# Actual vs Predicted Graph
# -----------------------------
plt.figure(figsize=(12,6))

plt.plot(y_test.values[:100], label="Actual Price")
plt.plot(y_pred[:100], label="Predicted Price")

plt.title("Actual vs Predicted Stock Prices")
plt.xlabel("Test Samples")
plt.ylabel("Closing Price")
plt.legend()

plt.savefig("graphs/actual_vs_predicted.png")
plt.show()

print("Actual vs Predicted graph saved successfully!")

# -----------------------------
# Correlation Heatmap
# -----------------------------
correlation = data[["Open", "High", "Low", "Close", "Volume"]].corr()

plt.figure(figsize=(8,6))

plt.imshow(correlation, cmap="coolwarm")

plt.colorbar()

plt.xticks(range(len(correlation.columns)), correlation.columns, rotation=45)
plt.yticks(range(len(correlation.columns)), correlation.columns)

plt.title("Correlation Heatmap")

plt.savefig("graphs/correlation_heatmap.png")

plt.show()

print("Correlation Heatmap saved successfully!")