import pandas as pd
import os

input_path = "data/raw/titanic.csv"
output_path = "data/processed/processed.csv"

os.makedirs("data/processed", exist_ok=True)

df = pd.read_csv(input_path)

# Drop columns that are not useful
df = df.drop(columns=["Cabin", "Ticket", "Name"])

# Fill missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Encode categorical variables
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

df.to_csv(output_path, index=False)
print("Preprocessing complete.")