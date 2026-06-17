import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv("dataset/churn.csv")

# Encode Gender
le = LabelEncoder()
df["gender"] = le.fit_transform(df["gender"])

# Encode Target
df["churn"] = df["churn"].map({
    "No":0,
    "Yes":1
})

# Features
X = df[["gender","age","monthlycharges","tenure"]]

# Target
y = df["churn"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

# Scale
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train,y_train)

# Prediction
pred = model.predict(X_test)

print("Accuracy:",accuracy_score(y_test,pred))

# Save
joblib.dump(model,"model/churn_model.pkl")
joblib.dump(scaler,"model/scaler.pkl")

print("Model Saved")