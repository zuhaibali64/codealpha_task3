# 🚗 Car Price Prediction using Machine Learning

Predict the selling price of a used car using Machine Learning based on features such as car age, present price, kilometers driven, fuel type, transmission, and ownership.

---

## 📌 Project Overview

This project uses a **Random Forest Regressor** to estimate the selling price of used cars. The dataset is preprocessed through feature engineering and categorical encoding before training the model. The trained model can predict the selling price of a car based on its specifications.

---

## 🎯 Objectives

- Predict used car selling prices.
- Perform data preprocessing and feature engineering.
- Train a regression model.
- Evaluate model performance.
- Save the trained model for future predictions.

---

## 📂 Dataset

**Dataset Features**

- Car_Name
- Year
- Present_Price
- Driven_kms
- Fuel_Type
- Selling_type
- Transmission
- Owner
- Selling_Price (Target)

---

## ⚙️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

---

## 🔄 Project Workflow

Dataset
↓
Data Cleaning
↓
Feature Engineering (Car Age)
↓
Label Encoding
↓
Train-Test Split
↓
Random Forest Regression
↓
Model Evaluation
↓
Save Trained Model
↓
Predict New Car Prices

---

## 📊 Machine Learning Model

**Algorithm**

- Random Forest Regressor

---

## 📈 Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

---

## 📁 Project Structure

```
Car-Price-Prediction/
│
├── dataset/
│   └── car data.csv
│
├── images/
│   ├── feature_importance.png
│   └── actual_vs_predicted.png
│
├── model/
│   └── car_price_model.pkl
│
├── car_price_prediction.py
├── requirements.txt
├── README.md
└── LICENSE
```

---

## 🚀 Future Improvements

- Hyperparameter tuning
- Compare multiple regression models
- Deploy using Streamlit or Flask
- Interactive web interface

---

## 👨‍💻 Author

**Zohaib Ali**

Computer Science Student

Machine Learning & AI Enthusiast
