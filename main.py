from data_analysis import show_analysis
import subprocess
import sys

def main():
    while True:
        print("\n===== PATHPREDICT AI FOR WELLNESS =====")
        print("1. View sample data analysis")
        print("2. Train machine learning model")
        print("3. Run demonstration prediction")
        print("4. Exit")

        choice = input("Enter your choice: ")

        if choice == "1":
            show_analysis()

        elif choice == "2":
            subprocess.run([sys.executable, "model.py"])

        elif choice == "3":
            subprocess.run([sys.executable, "prediction.py"])

        elif choice == "4":
            print("Thank you for using PathPredict AI!")
            break

        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()