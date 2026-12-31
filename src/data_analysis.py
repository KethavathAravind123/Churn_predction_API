
import pandas as pd 
import numpy as np 

df = pd.read_csv("dataset/Telecom_dataset.csv")

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

print("Missing values:")
print(df.isnull().sum())

df = df.dropna()

print("\nDataset Shape After Cleaning:")
print(df.shape)

print("\nTotalCharges Data Type:")
print(df["TotalCharges"].dtype)

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())


print("\nChurn Distribution:")
print(df["Churn"].value_counts())

print("\nNumerical Columns:")
print(df.describe())

print("\nCaategorical columns:")
categorical_columns = df.select_dtypes(include="object").columns

for col in categorical_columns:
    # print(f"\n{col}:")
    print(df[col].value_counts())

pd.to_numeric(df["TotalCharges"],errors="coerce")
print(df["TotalCharges"])

print(df.isnull().sum())

df = df.dropna()

print("\nDataset Shape After cleaning:")
print(df.shape)


X = df.drop(columns=["Churn","customerID","gender"])

Y = df["Churn"]

print("Features Shape:",X.shape)
print("Target Shape:",Y.shape)


print(X.columns)

from sklearn.preprocessing import LabelEncoder,StandardScaler

le = LabelEncoder()
st = StandardScaler()



y = le.fit_transform(Y)
print("Encoded Target:")
print(y[:10])


category_values = {
    col: sorted(X[col].unique().tolist())
    for col in X.select_dtypes(include=["str", "object"]).columns
}

X = pd.get_dummies(X , drop_first=True , dtype=int)
print("\nEncoded features:")
print(X.head())
print("\nNew Features shape:")
print(X.shape)


print("\nData Types:")
print(X.dtypes)

print("\nMissing Values:")
print(X.isnull().sum().sum())



from sklearn.model_selection import train_test_split


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

columns = ["tenure", "MonthlyCharges", "TotalCharges"]

X_train[columns] = st.fit_transform(X_train[columns])

X_test[columns] = st.transform(X_test[columns])

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


model = LogisticRegression(max_iter=2000)
model.fit(X_train , y_train)

y_pred = model.predict(X_test)
print("Predictions:")
print(y_pred[:20])

print("Accuracy:",accuracy_score(y_pred , y_test))



#Checking Labels importance Using the model 
importance = pd.DataFrame({
    "features":X_train.columns,
    "Importance":abs(model.coef_[0])
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)
print(importance)

remove_columns = [
    "PhoneService_Yes",
    "Partner_Yes",

]

X_train_reduced = X_train.drop(columns = remove_columns)
X_test_reduced = X_test.drop(columns = remove_columns)

model_reduced = LogisticRegression(max_iter=2000)

model_reduced.fit(X_train_reduced, y_train)

y_pred_reduced = model_reduced.predict(X_test_reduced)

print("Original Accuracy:", accuracy_score(y_test, y_pred) * 100)

print("Reduced Accuracy:", accuracy_score(y_test, y_pred_reduced) * 100)


import joblib

joblib.dump(model , "models/churn_model.pkl")
joblib.dump(st , "models/scaler.pkl")
joblib.dump(list(X_train.columns),"models/features.pkl")
joblib.dump(category_values , "models/categories.pkl")

print("Model and preprocessing objects saved successfully!")