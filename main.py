import subprocess
import sys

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
    print("Machine Learning Model: Random Forest /")
    print("Check model.py for the exact classifier used.")
    print("Dataset: Diabetes dataset")
    print("Purpose: Educational classification demonstration")
    print("Not a medical diagnosis.")


def run_diabetes_prediction():
    print("\nStarting Diabetes Classification...")
    subprocess.run(
        [sys.executable, "prediction.py"],
        check=False
    )


def main():
    while True:
        print("\n===== PATHPREDICT AI FOR WELLNESS =====")
        print("1. View Diabetes Dataset")
        print("2. View Diabetes Model Information")
        print("3. Run Diabetes Classification")
        print("4. Train Heart Disease Model")
        print("5. Run Heart Disease Classification")
        print("6. Exit")

        choice = input("\nEnter your choice: ").strip()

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
            print("\nThank you for using PathPredict AI!")
            break

        else:
            print("Invalid choice. Enter a number from 1 to 6.")


if __name__ == "__main__":
    main()