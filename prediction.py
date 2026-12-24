import pickle
import pandas as pd

# Load the trained model
with open("wellness_model.pkl", "rb") as file:
    model = pickle.load(file)

print("===== PATHPREDICT AI FOR WELLNESS =====")
print("Educational demonstration only")

try:
    age = int(input("Enter your age: "))
    bmi = float(input("Enter your BMI: "))
    bp = float(input("Enter blood pressure value: "))
    glucose = float(input("Enter glucose value: "))

    if age <= 0 or bmi <= 0 or bp <= 0 or glucose <= 0:
        print("Please enter positive values.")
    else:
        user_data = pd.DataFrame({
            "Age": [age],
            "BMI": [bmi],
            "BloodPressure": [bp],
            "Glucose": [glucose]
        })

        result = model.predict(user_data)

        print("\nDemonstration prediction completed!")
        print("Demo group:", result[0])
        print("This is an artificial training label, not a health assessment.")

except ValueError:
    print("Invalid input. Please enter numeric values.")