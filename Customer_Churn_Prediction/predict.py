import pandas as pd
import joblib

# -----------------------------
# Load Model and Encoders
# -----------------------------
model = joblib.load("models/churn_model.pkl")
label_encoders = joblib.load("models/label_encoders.pkl")

# -----------------------------
# Enter Customer Details
# -----------------------------
customer = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 24,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.50,
    "TotalCharges": 2052.00
}

# -----------------------------
# Convert to DataFrame
# -----------------------------
df = pd.DataFrame([customer])

# -----------------------------
# Encode Categorical Columns
# -----------------------------
for column in df.columns:
    if column in label_encoders:
        le = label_encoders[column]
        df[column] = le.transform(df[column])

# -----------------------------
# Predict
# -----------------------------
prediction = model.predict(df)

# -----------------------------
# Display Result
# -----------------------------
if prediction[0] == 1:
    print("Prediction: Customer is likely to CHURN.")
else:
    print("Prediction: Customer is likely to STAY.")