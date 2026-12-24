import pickle
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "wellness_model.pkl"

# Load trained model
with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

def run_prediction():
    print("\n===== PATHPREDICT AI =====")
    print("Educational Diabetes Classification")
    print("Enter the following sample values:\n")

    try:
        pregnancies = float(input("Pregnancies: "))
        glucose = float(input("Glucose: "))
        blood_pressure = float(input("Blood Pressure: "))
        skin_thickness = float(input("Skin Thickness: "))
        insulin = float(input("Insulin: "))
        bmi = float(input("BMI: "))
        diabetes_pedigree = float(input("Diabetes Pedigree Function: "))
        age = float(input("Age: "))

        values = pd.DataFrame([{
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": diabetes_pedigree,
            "Age": age
        }])

        result = model.predict(values)[0]
        probabilities = model.predict_proba(values)[0]

        print("\n===== MODEL RESULT =====")

        if result == 1:
            print("Dataset classification: Positive (class 1)")
        else:
            print("Dataset classification: Negative (class 0)")

        print(f"Model probability for class 1: {probabilities[1]:.2%}")

        print("\nNote: This is an educational model result,")
        print("not a medical diagnosis or personal health assessment.")

    except ValueError:
        print("Please enter valid numeric values.")

if __name__ == "__main__":
    run_prediction()