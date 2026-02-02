# ========= IMPORTS =========
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import mean_squared_error, r2_score

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LinearRegression


print("Script started")


# ========= LOAD DATA =========
df = pd.read_csv("dataset/titanic.csv")


# ========= DATA CLEANING =========

df.drop_duplicates(inplace=True)

# fill missing numeric
df.fillna(df.mean(numeric_only=True), inplace=True)

# encode ALL categorical columns automatically
df = pd.get_dummies(df, drop_first=True)

# remove useless id column
df.drop(["PassengerId"], axis=1, inplace=True, errors="ignore")


# ========= SPLIT DATA =========
X = df.drop("Survived", axis=1)
y = df["Survived"]

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ========= CLASSIFICATION MODELS =========
models = {
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC()
}

print("\n=== Classification Results ===")

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred)
    rec = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)

    print(f"{name}")
    print(f"Accuracy: {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall: {rec:.3f}")
    print(f"F1 Score: {f1:.3f}\n")


# ========= LINEAR REGRESSION =========
print("=== Linear Regression Results ===")

lr = LinearRegression()
lr.fit(X_train, y_train)

pred = lr.predict(X_test)

mse = mean_squared_error(y_test, pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, pred)

print(f"MSE: {mse:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R2: {r2:.3f}")
