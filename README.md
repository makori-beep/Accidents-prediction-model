# Accidents-prediction-model

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import joblib


np.random.seed(42)
data = pd.DataFrame({
    'vehicle_speed': np.random.randint(40, 120, 100),
    'weather_condition': np.random.randint(1, 4, 100),
    'road_type': np.random.randint(1, 4, 100),
    'light_condition': np.random.randint(1, 4, 100),
    'driver_age': np.random.randint(18, 65, 100)
})


data['accident_severity'] = (
    0.05 * data['vehicle_speed'] +
    0.3 * data['weather_condition'] +
    0.2 * data['road_type'] +
    0.1 * data['light_condition'] -
    0.02 * data['driver_age'] +
    np.random.normal(0, 2, 100)
)


X = data[['vehicle_speed', 'weather_condition', 'road_type', 'light_condition', 'driver_age']]
y = data['accident_severity']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = LinearRegression()
model.fit(X_train, y_train)


joblib.dump(model, 'accident_severity_model.pkl')
print("Model saved successfully!")
