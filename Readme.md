# 🏠 House Price Prediction

## 📌 Project Overview

House Price Prediction is a Machine Learning project that predicts the estimated price of a house based on different property features.

The project uses a **Random Forest Regression** algorithm to analyze property details and generate price predictions. A simple and interactive web application is developed using Streamlit, allowing users to enter house details and get estimated prices.

## 🎯 Project Objective

The main objective of this project is to build a machine learning model that helps estimate house prices based on important factors such as property area, number of bedrooms, bathrooms, age, location, and parking availability.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest Regressor
- Streamlit
- Pickle

## 📊 Dataset Information

The dataset contains the following features:

| Feature | Description |
|---|---|
| area_sqft | Total area of the house in square feet |
| bedrooms | Number of bedrooms |
| bathrooms | Number of bathrooms |
| age_years | Age of the property |
| location | Location of the property |
| parking | Parking availability |
| price_lakhs | House price in lakhs (Target Variable) |

## ⚙️ Project Workflow

1. Load the house price dataset.
2. Perform data preprocessing.
3. Separate input features and target variable.
4. Handle categorical features using One-Hot Encoding.
5. Split the dataset into training and testing sets.
6. Train the Random Forest Regression model.
7. Evaluate model performance.
8. Save the trained model using Pickle.
9. Develop a web application using Streamlit
