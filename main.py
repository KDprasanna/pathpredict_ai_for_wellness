import subprocess
import sys
from pathlib import Path

from data_analysis import df
from heart_disease_model import (
    train_heart_model,
    predict_heart_disease
)


def show_diabetes_dataset():
    print("\n===== DIABETES DATASET PREVIEW =====")
    print(df.head())
    print("\nDataset shape:", df.shape)
    print("\nDataset columns:")
    print(df.columns.tolist())


def show_diabetes_model_info():
    print("\n===== DIABETES MODEL INFORMATION =====")
    print("Machine Learning Model: Logistic Regression")
    print("Dataset: Diabetes dataset")
    print("Total records:", len(df))
    print("Input features: 8")
    print("Target column: y")
    print("Purpose: Educational classification demonstration")
    print("Not a medical diagnosis.")


def run_diabetes_prediction():
    print("\nStarting Diabetes Classification...")
    prediction_file = Path(__file__).parent / "prediction.py"

    subprocess.run(
        [sys.executable, str(prediction_file)],
        check=False
    )


def show_heart_model_info():
    print("\n===== HEART DISEASE MODEL INFORMATION =====")
    print("Machine Learning Model: Random Forest")
    print("Dataset: Cleveland Heart Disease dataset")
    print("Input features: 13")
    print("Purpose: Educational classification demonstration")
    print("Not a medical diagnosis.")


def main():
    while True:
        print("\n===== PATHPREDICT AI FOR WELLNESS =====")
        print("1. View Diabetes Dataset")
        print("2. View Diabetes Model Information")
        print("3. Run Diabetes Prediction")
        print("4. Train Heart Disease Model")
        print("5. Run Heart Disease Prediction")
        print("6. View Heart Disease Model Information")
        print("7. Exit")

        choice = input("\nEnter your choice (1-7): ").strip()

        if choice == "1":
            show_diabetes_dataset()

        elif choice == "2":
            show_diabetes_model_info()

        elif choice == "3":
            run_diabetes_prediction()

        elif choice == "4":
            train_heart_model()

        elif choice == "5":
            predict_heart_disease()

        elif choice == "6":
            show_heart_model_info()

        elif choice == "7":
            print("\nThank you for using PathPredict AI!")
            break

        else:
            print("Invalid choice. Enter a number from 1 to 7.")


if __name__ == "__main__":
    main()