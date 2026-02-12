import pandas as pd
import os

input_path = "data/processed/processed.csv"
output_path = "features/features.csv"

os.makedirs("features", exist_ok=True)

df = pd.read_csv(input_path)

# Create a new feature: FamilySize
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# Drop PassengerId if present
if "PassengerId" in df.columns:
    df = df.drop(columns=["PassengerId"])

df.to_csv(output_path, index=False)
print("Feature engineering complete.")