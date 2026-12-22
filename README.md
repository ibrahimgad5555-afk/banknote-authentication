# Banknote Authentication

Binary classifier that tells authentic banknotes from forged ones using four features extracted from banknote images (variance, skewness, curtosis, entropy).

## Results (20% hold-out test set)

| Model | Accuracy |
|---|---|
| Logistic Regression | 0.9855 |
| Naive Bayes | 0.8073 |

## Run

```
pip install -r requirements.txt
python banknote_classifier.py
```

## Files

- `banknote_classifier.py`: data loading, train/test split, training and evaluation
- `Banknote_Authentication.csv`: dataset (1372 samples, 4 features, binary label)
