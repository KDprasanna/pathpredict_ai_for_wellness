import pickle
import pandas as pd
from pathlib import Path

def run_prediction():
    model_path = Path(__file__).parent / "wellness_model.pkl"

    with open(model_path, "rb") as file:
        model = pickle.load(file)

    features = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ]

    print("\n===== DIABETES CLASSIFICATION DEMO =====")
    print("Enter the following details:")

    values = []
    for feature in features:
        value = float(input(f"{feature}: "))
        values.append(value)

    patient_data = pd.DataFrame([values], columns=features)

    prediction = model.predict(patient_data)[0]
    probability = model.predict_proba(patient_data)[0][1]

    print("\n===== MODEL RESULT =====")

    if prediction == 1:
        print("Dataset classification: Positive (class 1)")
    else:
        print("Dataset classification: Negative (class 0)")

    print(f"Model probability for class 1: {probability * 100:.2f}%")
    print("\nEducational demonstration only.")
    print("This result is not a medical diagnosis.")