"""Classify banknotes as authentic or forged from four image measurements."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

DATA_PATH = "Banknote_Authentication.csv"
TARGET = "class"


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    print("Shape:", df.shape)
    print("Missing values:", df.isnull().sum().sum())
    print("Class counts:", df[TARGET].value_counts().to_dict())
    return df


def split_data(df, test_size=0.2, seed=42):
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def evaluate(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"\n{name}")
    print(f"  Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"  Recall   : {recall_score(y_test, y_pred):.4f}")
    print(f"  F1-score : {f1_score(y_test, y_pred):.4f}")
    print("  Confusion matrix:\n", confusion_matrix(y_test, y_pred))


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    print("Train:", X_train.shape, "Test:", X_test.shape)

    models = {
        "Logistic Regression": LogisticRegression(),
        "Naive Bayes": GaussianNB(),
    }
    for name, model in models.items():
        evaluate(name, model, X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()
