import pandas as pd

# Sample data created only for learning
data = {
    "Age": [22, 25, 30, 35, 40, 45, 50, 55,
            28, 32, 38, 42, 48, 52, 60, 33],
    "BMI": [21, 23, 24, 26, 28, 30, 31, 33,
            22, 25, 27, 29, 30, 32, 34, 24],
    "BloodPressure": [110, 115, 120, 125, 130, 140, 145, 150,
                      118, 122, 128, 135, 142, 148, 155, 120],
    "Glucose": [85, 90, 95, 100, 110, 130, 145, 160,
                88, 92, 98, 105, 120, 135, 150, 95]
}

df = pd.DataFrame(data)

def show_analysis():
    print("\n===== SAMPLE DATASET =====")
    print(df.to_string(index=False))

    print("\n===== AVERAGE VALUES =====")
    print(df.mean())

    print("\n===== DATA SUMMARY =====")
    print(df.describe())

if __name__ == "__main__":
    show_analysis()