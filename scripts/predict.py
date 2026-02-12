import pandas as pd
import joblib
import os

input_path = "features/features.csv"
model_path = "models/model.pkl"
output_path = "results/predictions.csv"

os.makedirs("results", exist_ok=True)

df = pd.read_csv(input_path)
X = df.drop("Survived", axis=1)

model = joblib.load(model_path)
predictions = model.predict(X)

df["Predicted"] = predictions
df.to_csv(output_path, index=False)
print("Predictions generated.")