import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ------------------------------------
# Load Dataset
# ------------------------------------
df = pd.read_csv("dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("First 5 Rows")
print(df.head())

print("\nDataset Shape:", df.shape)

# ------------------------------------
# Data Cleaning
# ------------------------------------

# Remove Customer ID
if "customerID" in df.columns:
    df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges to Numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Fill Missing Values
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

# ------------------------------------
# Encode Categorical Columns
# ------------------------------------
label_encoders = {}

for column in df.columns:
    if df[column].dtype == object:
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le

# ------------------------------------
# Features and Target
# ------------------------------------
X = df.drop("Churn", axis=1)
y = df["Churn"]

# ------------------------------------
# Train-Test Split
# ------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ------------------------------------
# Build Random Forest Model
# ------------------------------------
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ------------------------------------
# Predictions
# ------------------------------------
y_pred = model.predict(X_test)

# ------------------------------------
# Model Evaluation
# ------------------------------------
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy : {:.2f}%".format(accuracy * 100))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

# ------------------------------------
# Identify Key Factors
# ------------------------------------
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop Factors Affecting Customer Churn")
print(feature_importance)

# ------------------------------------
# Save Model
# ------------------------------------
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/churn_model.pkl")
joblib.dump(label_encoders, "models/label_encoders.pkl")

print("\nModel saved successfully!")
print("Model Location : models/churn_model.pkl")
print("Encoders Saved : models/label_encoders.pkl")