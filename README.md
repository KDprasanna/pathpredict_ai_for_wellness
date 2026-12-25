# PathPredict AI for Wellness

## Project Overview

PathPredict AI for Wellness is a machine learning-based project designed to demonstrate the classification of two chronic diseases: Diabetes and Heart Disease.

The project uses Python and machine learning algorithms to analyse health-related input data and generate educational classification results.

## Objectives

- Analyse health-related datasets.
- Build machine learning classification models.
- Demonstrate diabetes classification.
- Demonstrate heart disease classification.
- Evaluate model performance.
- Generate predictions using user input.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Machine Learning
- VS Code

## Machine Learning Models

### 1. Diabetes Classification

- Algorithm: Logistic Regression
- Dataset: Diabetes dataset
- Total records: 768
- Input features: 8
- Target column: `y`
- Test accuracy: 71.43%

### 2. Heart Disease Classification

- Algorithm: Random Forest Classifier
- Dataset: Cleveland Heart Disease dataset
- Input features: 13
- Test accuracy: Approximately 89%

*Accuracy values are from the current test runs and are educational results, not clinical performance claims.*

## Project Features

- Diabetes dataset analysis
- Statistical data summary
- Diabetes model training and evaluation
- Diabetes prediction using user inputs
- Heart disease model training and evaluation
- Heart disease prediction using user inputs
- Confusion matrix and classification report
- Interactive command-line menu

## Project Structure

```text
pathpredict_ai_wellness/
│
├── data/
│   ├── diabetes.csv
│   └── processed.cleveland.data
│
├── data_analysis.py
├── model.py
├── prediction.py
├── heart_disease_model.py
├── main.py
├── requirements.txt
├── wellness_model.pkl
├── heart_disease_model.pkl
└── README.md
```

## Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/KDprasanna/pathpredict_ai_wellness.git
```

### Step 2: Open the Project Folder

```bash
cd pathpredict_ai_wellness
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run Data Analysis

```bash
python data_analysis.py
```

### Step 5: Train the Diabetes Model

```bash
python model.py
```

### Step 6: Train the Heart Disease Model

```bash
python heart_disease_model.py
```

### Step 7: Run the Main Application

```bash
python main.py
```

## Model Evaluation

The models are evaluated using:

- Accuracy Score
- Confusion Matrix
- Precision
- Recall
- F1-Score
- Classification Report

## Future Enhancements

- Develop a web-based user interface.
- Add more chronic disease datasets.
- Improve model evaluation and validation.
- Create interactive health data visualizations.
- Add secure user data management.

## Disclaimer

This project is developed for educational and learning purposes only.

The predictions are not medical diagnoses and must not be used for medical decisions. Consult qualified healthcare professionals for medical advice.

## Author

**KAMASANI DILLI PRASANNA**

B.Tech – Computer Science and Engineering

GitHub: https://github.com/KDprasanna

## Project Status

Educational machine learning prototype with diabetes and heart disease classification demonstrations.