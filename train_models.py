import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
data = pd.read_csv("student_data.csv")

# Features & target
X = data.drop("stress_level", axis=1)
y = data["stress_level"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Models
log_model = LogisticRegression(max_iter=300)
svm_model = SVC(probability=True)
knn_model = KNeighborsClassifier(n_neighbors=3)

# Train
log_model.fit(X_train, y_train)
svm_model.fit(X_train, y_train)
knn_model.fit(X_train, y_train)

# Accuracy
log_acc = accuracy_score(y_test, log_model.predict(X_test))
svm_acc = accuracy_score(y_test, svm_model.predict(X_test))
knn_acc = accuracy_score(y_test, knn_model.predict(X_test))

print("Model Accuracy:")
print(f"Logistic Regression: {log_acc:.2f}")
print(f"SVM: {svm_acc:.2f}")
print(f"KNN: {knn_acc:.2f}")

# Save models
models = {
    "logistic": log_model,
    "svm": svm_model,
    "knn": knn_model,
    "accuracy": {
        "logistic": log_acc,
        "svm": svm_acc,
        "knn": knn_acc
    }
}

with open("models.pkl", "wb") as f:
    pickle.dump(models, f)

print("✅ Models saved successfully!")