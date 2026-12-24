import pandas as pd
import pickle
from sklearn.tree import DecisionTreeClassifier
from data_analysis import df

# Create demonstration labels
# These are artificial training labels, not medical categories.
labels = [
    0, 0, 0, 0, 1, 1, 1, 1,
    0, 0, 0, 1, 1, 1, 1, 0
]

features = ["Age", "BMI", "BloodPressure", "Glucose"]

X = df[features]
y = labels

# Train the model
model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

# Save the trained model
with open("wellness_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model trained successfully!")
print("Model saved as wellness_model.pkl")
print("Training accuracy:", model.score(X, y))
print("Note: Accuracy is on synthetic demonstration data.")