PathPredict AI for Wellness

Project Overview

PathPredict AI for Wellness is an educational machine-learning project that demonstrates diabetes classification using a Random Forest Classifier.

The application allows users to view sample data, understand the trained model, and run a demonstration classification using input values.

Features

- View sample diabetes dataset.
- Train a Random Forest machine-learning model.
- Evaluate the model using test data.
- Save the trained model using Pickle.
- Enter sample values and run a classification.
- Display the model's class prediction and probability.

Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Pickle

Project Structure

pathpredict_ai_wellness/
├── data/
│   └── diabetes.csv
├── data_analysis.py
├── main.py
├── model.py
├── prediction.py
├── wellness_model.pkl
├── requirements.txt
└── README.md

Installation

1. Install Python.
2. Install the required libraries:

pip install -r requirements.txt

How to Run

Train the machine-learning model:

python model.py

Run the application:

python main.py

Machine Learning Method

The project uses a Random Forest Classifier trained with the dataset's "y" target column.

The dataset is divided into training and testing sets to evaluate model performance.

Limitations and Disclaimer

This is an educational machine-learning demonstration using a limited diabetes dataset. Its predictions are not medically validated and must not be used for diagnosis, treatment, or personal health decisions.

Author

KAMASANI DILLI PRASANNA

B.Tech – Computer Science and Engineering