import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv("dataset/churn.csv")

# Encode Gender
le = LabelEncoder()
df["gender"] = le.fit_transform(df["gender"])

# Encode Churn
df["churn"] = df["churn"].map({
    "No": 0,
    "Yes": 1
})

X = df[["gender", "age", "monthlycharges", "tenure"]]
y = df["churn"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier()
}

print("\nModel Comparison\n")

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print(
        f"{name}: {accuracy*100:.2f}%"
    )