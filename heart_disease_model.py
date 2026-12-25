import pandas as pd
import pickle
from pathlib import Path
from urllib.request import urlretrieve

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

MODEL_PATH = BASE_DIR / "heart_disease_model.pkl"

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak",
    "slope", "ca", "thal"
]

URL = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/heart-disease/"
    "processed.cleveland.data"
)


def train_heart_model():
    dataset_path = DATA_DIR / "processed.cleveland.data"

    if not dataset_path.exists():
        print("Downloading heart disease dataset...")
        urlretrieve(URL, dataset_path)

    columns = COLUMNS + ["target"]

    df = pd.read_csv(
        dataset_path,
        names=columns,
        na_values="?"
    )

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["target"])

    X = df[COLUMNS]
    y = (df["target"] > 0).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\n===== HEART DISEASE MODEL EVALUATION =====")
    print("Dataset records:", len(df))
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print(
        "Test accuracy:",
        round(accuracy_score(y_test, predictions) * 100, 2),
        "%"
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(model, file)

    print("\nHeart disease model trained and saved successfully!")
    print("Educational demonstration only.")


def predict_heart_disease():
    if not MODEL_PATH.exists():
        print("Please train the heart disease model first.")
        return

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    print("\n===== HEART DISEASE CLASSIFICATION DEMO =====")
    print("Enter the following 13 dataset values:")

    values = []

    for feature in COLUMNS:
        value = float(input(f"{feature}: "))
        values.append(value)

    input_data = pd.DataFrame([values], columns=COLUMNS)

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        print("Dataset classification: Positive class")
    else:
        print("Dataset classification: Negative class")

    print("Model probability for positive class:",
          round(probability * 100, 2), "%")

    print("Educational demonstration only.")
    print("This is NOT a medical diagnosis or health assessment.")


if __name__ == "__main__":
    train_heart_model()