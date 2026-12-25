import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the diabetes dataset
df = pd.read_csv("data/diabetes.csv")

# Separate input features and actual target labels
X = df.drop(columns=["y"])
y = df["y"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Build the machine-learning pipeline
model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

# Train the model
model.fit(X_train, y_train)

# Evaluate on unseen test data
predictions = model.predict(X_test)

print("\n===== DIABETES MODEL EVALUATION =====")
print("Dataset records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Test accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Save the trained model
with open("wellness_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel trained and saved successfully!")