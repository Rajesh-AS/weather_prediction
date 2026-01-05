import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("weather_data.csv")

print("Dataset Columns:", data.columns)

# ✅ Use ONLY first 2 columns as features
X = data.iloc[:, :2]
y = data.iloc[:, -1]   # Target column

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Naive Bayes model
model = GaussianNB()
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

# Save model
joblib.dump(model, "weather_model.pkl")
print("✅ Naive Bayes model saved as weather_model.pkl")
