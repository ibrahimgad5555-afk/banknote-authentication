# Banknote Authentication

University project for the AI course at Badr University in Assiut.

A machine learning model that classifies banknotes into two classes (authentic or forged) from four measurements taken from their images.

## Dataset
`Banknote_Authentication.csv` has 1372 rows (banknotes) and 5 columns. It matches the public Banknote Authentication dataset from the UCI Machine Learning Repository.

| Column | Meaning |
|---|---|
| variance | Variance of the wavelet-transformed image |
| skewness | Skewness of the wavelet-transformed image |
| curtosis | Curtosis of the wavelet-transformed image |
| entropy | Entropy of the image |
| class | Target label (0 or 1) |

Class 0 has 762 samples and class 1 has 610.

## Method
1. Load and explore the data with pandas.
2. Separate the features (X) from the label (y).
3. Split into 80% training and 20% testing (`random_state=42`).
4. Train a Logistic Regression model on the training set.
5. Predict the test set and measure accuracy.

## Result
Accuracy on the test set: **98.55%** (271 of 275 banknotes classified correctly).

The evaluation uses a single train/test split, so the number is an estimate.

## Run it
```
pip install -r requirements.txt
jupyter notebook Banknote_Authentication.ipynb
```
Or upload the notebook and the CSV to Google Colab and choose Runtime, Run all.

## Files
- `Banknote_Authentication.ipynb`: code and report
- `Banknote_Authentication.csv`: dataset
- `requirements.txt`: Python packages
