import requests
import os

url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
output_path = "data/raw/titanic.csv"

os.makedirs("data/raw", exist_ok=True)

response = requests.get(url)
with open(output_path, "wb") as f:
    f.write(response.content)

print("Titanic dataset downloaded successfully.")