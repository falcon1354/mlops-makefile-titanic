import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os

input_path = "features/features.csv"
model_path = "models/model.pkl"
output_path = "results/evaluation.txt"

os.makedirs("results", exist_ok=True)

df = pd.read_csv(input_path)
X = df.drop("Survived", axis=1)
y_true = df["Survived"]

model = joblib.load(model_path)
y_pred = model.predict(X)

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

with open(output_path, "w") as f:
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall: {recall:.4f}\n")
    f.write(f"F1-score: {f1:.4f}\n")

print("Evaluation complete.")