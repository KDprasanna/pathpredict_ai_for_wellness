from data_analysis import df
from model import model
from prediction import run_prediction


def main():
    while True:
        print("\n===== PATHPREDICT AI FOR WELLNESS =====")
        print("1. View sample dataset")
        print("2. View model information")
        print("3. Run diabetes classification")
        print("4. Exit")

        choice = input("\nEnter your choice: ")

        if choice == "1":
            print("\nDataset Preview:")
            print(df.head())

        elif choice == "2":
            print("\nMachine Learning Model:")
            print("Random Forest Classifier")
            print("Trained using the diabetes dataset.")

        elif choice == "3":
            run_prediction()

        elif choice == "4":
            print("Thank you for using PathPredict AI!")
            break

        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()