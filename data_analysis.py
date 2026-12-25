from pathlib import Path
import pandas as pd

# Get the project folder
BASE_DIR = Path(__file__).resolve().parent

# Load the actual diabetes dataset
DATA_PATH = BASE_DIR / "data" / "diabetes.csv"

df = pd.read_csv(DATA_PATH)


def show_analysis():
    print("\n===== DIABETES DATASET =====")
    print(df.head())

    print("\n===== DATASET INFORMATION =====")
    print("Total records:", df.shape[0])
    print("Total columns:", df.shape[1])

    print("\n===== COLUMN NAMES =====")
    print(df.columns.tolist())

    print("\n===== STATISTICAL SUMMARY =====")
    print(df.describe())

    print("\n===== TARGET DISTRIBUTION =====")
    print(df["y"].value_counts())


if __name__ == "__main__":
    show_analysis()