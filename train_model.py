import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Load dataset
data = pd.read_csv("weather_data.csv")
print("Dataset Columns:", data.columns)

# Features and target
X = data[['hours_sunlight', 'humidity_level']]
y = data['daily_temperature']   # CONTINUOUS TARGET

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))

# Save model
joblib.dump(model, "weather_model.pkl")
print("✅ Weather model trained and saved successfully")
