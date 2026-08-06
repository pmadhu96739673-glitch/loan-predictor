import os
from pathlib import Path

import joblib
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier


def prepare_training_data(csv_path="data/loan_data.csv"):
    data = pd.read_csv(csv_path)

    if "Loan_ID" in data.columns:
        data = data.drop("Loan_ID", axis=1)

    for column in data.columns:
        if is_numeric_dtype(data[column]):
            data[column] = data[column].fillna(data[column].mean())
        else:
            data[column] = data[column].fillna(data[column].mode()[0])

    for column in data.columns:
        if not is_numeric_dtype(data[column]):
            data[column] = data[column].astype(str)
            data[column] = LabelEncoder().fit_transform(data[column])

    X = data.drop("Loan_Status", axis=1)
    y = data["Loan_Status"]
    return X, y


def train_and_save_model(csv_path="data/loan_data.csv", model_path="models/loan_model.pkl"):
    X, y = prepare_training_data(csv_path)
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return model


if __name__ == "__main__":
    train_and_save_model()
    print("===================================")
    print("Model Trained Successfully")
    print("Model Saved in models folder")
    print("===================================")