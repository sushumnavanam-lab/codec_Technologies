# Stock Price Predictor

## Overview

The **Stock Price Predictor** is a Machine Learning project that predicts the closing price of a stock using historical stock market data. The project uses the **Linear Regression** algorithm to learn the relationship between stock features and predict the closing price.

A graphical user interface (GUI) is also developed using **Tkinter**, allowing users to enter stock information and obtain predictions easily.

---

# Objectives

* Predict stock closing prices using historical data.
* Apply machine learning techniques for regression analysis.
* Preprocess and clean stock market data.
* Evaluate the performance of the prediction model.
* Visualize the relationship between actual and predicted prices.
* Provide a simple graphical interface for user interaction.

---

# Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
* Joblib
* Tkinter
* tkcalendar

---

# Machine Learning Algorithm

**Linear Regression**

The model predicts the stock's closing price using the following features:

* Open Price
* High Price
* Low Price
* Volume

---

# Dataset

The project uses historical **Apple (AAPL)** stock market data.

Dataset Attributes:

* Date
* Open
* High
* Low
* Close
* Volume

---

# Features

* Data preprocessing and cleaning
* Feature selection
* Linear Regression model training
* Stock price prediction
* Model evaluation
* Actual vs Predicted graph
* Correlation Heatmap
* Feature Importance analysis
* Save trained model using Joblib
* User-friendly Tkinter GUI
* Modern interface
* Date selector
* Reset button
* Exit button

---

# Performance Evaluation

The model performance is measured using:

* R² Score
* Mean Absolute Error (MAE)
* Mean Squared Error (MSE)
* Root Mean Squared Error (RMSE)

---

# Project Structure

```text
Stock_Price_Predictor/
│
├── dataset/
│   └── AAPL_stock_2015_2025.csv
│
├── models/
│   └── stock_price_model.pkl
│
├── graphs/
│   ├── actual_vs_predicted.png
│   ├── correlation_heatmap.png
│   └── feature_importance.png
│
├── train.py
├── predict.py
├── gui.py
├── requirements.txt
└── README.md
```

---

# How to Run

## 1. Install Dependencies

```bash
pip install pandas numpy matplotlib scikit-learn joblib tkcalendar
```

## 2. Train the Model

```bash
python train.py
```

The trained model will be saved in the **models** folder.

## 3. Launch the GUI

```bash
python gui.py
```

Enter the following values:

* Open Price
* High Price
* Low Price
* Volume

Click the **Predict** button to view the predicted closing price.

---

# Output

The project generates:

* Trained Machine Learning Model
* Predicted Stock Closing Price
* Actual vs Predicted Graph
* Correlation Heatmap
* Feature Importance Graph
* Interactive Desktop GUI

Advantages
Simple and easy to use.
Fast prediction using Linear Regression.
Easy-to-understand graphical interface.
Visualizes important relationships in the dataset.
Suitable for beginners learning Machine Learning.