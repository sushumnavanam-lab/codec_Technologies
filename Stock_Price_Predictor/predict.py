import joblib
import numpy as np

# Load the trained model
model = joblib.load("models/stock_price_model.pkl")

print("Enter the stock details:")

open_price = float(input("Open Price: "))
high_price = float(input("High Price: "))
low_price = float(input("Low Price: "))
volume = int(input("Volume: "))

# Prepare input
input_data = np.array([[open_price, high_price, low_price, volume]])

# Predict
predicted_close = model.predict(input_data)

print("\nPredicted Closing Price: ${:.2f}".format(predicted_close[0]))