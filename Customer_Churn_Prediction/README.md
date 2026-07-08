# Customer Churn Prediction

## Project Description

Customer Churn Prediction is a Machine Learning project that predicts whether a customer is likely to leave a service based on historical customer data. The project uses a Random Forest Classifier to classify customers as either "Churn" or "Stay".

---

## Features

- Data preprocessing
- Handling missing values
- Label encoding for categorical features
- Random Forest classification
- Model training and testing
- Prediction on new customer data
- Model saved using Joblib

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

---

## Dataset

Dataset: IBM Telco Customer Churn Dataset

File Name:
WA_Fn-UseC_-Telco-Customer-Churn.csv

---

## Project Structure

Customer_Churn_Prediction/

├── dataset/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv

├── models/
│   ├── churn_model.pkl
│   └── label_encoders.pkl

├── train.py
├── predict.py
├── requirements.txt
└── README.md

---

## How to Run

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Train the Model

```bash
python train.py
```

### Predict Customer Churn

```bash
python predict.py
```

---

## Machine Learning Algorithm

- Random Forest Classifier

---

## Output

The model predicts whether a customer is:

- Customer is likely to STAY
- Customer is likely to CHURN

---

## Future Improvements

- Add Flask web interface
- Improve model accuracy
- Perform feature engineering
- Compare multiple machine learning algorithms
- Deploy the model online

---

