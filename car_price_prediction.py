import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# loading dataset
df = pd.read_csv("car data.csv")

print(df.head())
print(df.info())
print(df.describe())

# checking for missing values
print(df.isnull().sum())

#Feature Engineering
df["Car_Age"] = 2026 - df["Year"]

df.drop("Year", axis=1, inplace=True)

# Encoding categorical variables
encoder = LabelEncoder()

categorical_cols = [
    "Car_Name",
    "Fuel_Type",
    "Selling_type",
    "Transmission"
]

for col in categorical_cols:
    df[col] = encoder.fit_transform(df[col])
    
    
# define features and target variable
X = df.drop("Selling_Price", axis=1)

y = df["Selling_Price"]

#train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# train random forest regressor model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

#make predictions
y_pred = model.predict(X_test)


#Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error :", mae)
print("Mean Squared Error :", mse)
print("Root Mean Squared Error :", rmse)
print("R2 Score :", r2)

#Feature Importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

importance.sort_values().plot(
    kind="barh",
    figsize=(10,6)
)

plt.title("Feature Importance")
plt.xlabel("Importance")
plt.show()

#Actual VS Predicted Graph
plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Prices")

plt.show()

#Save the model
joblib.dump(model, "car_price_model.pkl")

#load the model
loaded_model = joblib.load("car_price_model.pkl")

#predict new car price
sample = [[
    50,        # Car_Name (encoded)
    5.5,       # Present Price
    40000,     # Driven_kms
    1,         # Fuel_Type
    0,         # Selling_type
    1,         # Transmission
    0,         # Owner
    5          # Car_Age
]]

prediction = loaded_model.predict(sample)

print("Predicted Selling Price:", prediction[0])