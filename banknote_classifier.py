import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("Banknote_Authentication.csv")
print(df.head())
df.info()

x = df.drop("class", axis=1)
y = df["class"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)
print(x_train.shape, y_train.shape)
print(x_test.shape, y_test.shape)

model_NB = GaussianNB()
model_NB.fit(x_train, y_train)
y_pred = model_NB.predict(x_test)
accuracy_NB = accuracy_score(y_test, y_pred)
print("Naive Bayes accuracy:", accuracy_NB)

model_LR = LogisticRegression(solver="liblinear", max_iter=200)
model_LR.fit(x_train, y_train)
y_pred = model_LR.predict(x_test)
accuracy_LR = accuracy_score(y_test, y_pred)
print("Logistic Regression accuracy:", accuracy_LR)
