# 1. Import libraries
import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# 2. Load dataset
df = pd.read_csv("house_price.csv")

print("Dataset Loaded Successfully")
print(df.head())


# 3. Separate input and output
X = df.drop("price_lakhs", axis=1)
y = df["price_lakhs"]


# 4. Identify categorical columns
categorical_columns = ["location", "parking"]


# 5. Encode categorical data
preprocessor = ColumnTransformer(
    transformers=[
        ("encoder", OneHotEncoder(handle_unknown="ignore"),
         categorical_columns)
    ],
    remainder="passthrough"
)


# 6. Create machine learning pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])


# 7. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# 8. Train model
model.fit(X_train, y_train)

print("\nModel Training Completed!")


# 9. Predict test data
y_pred = model.predict(X_test)


# 10. Evaluate model
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("MAE:", round(mae, 2))
print("R2 Score:", round(r2, 4))


# 11. Save trained model using pickle
with open("house_price_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel Saved Successfully!")
print("File Name: house_price_model.pkl")