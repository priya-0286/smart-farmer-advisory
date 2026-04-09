import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler

print("Creating scaler...")

data = pd.read_csv("crop_data.csv")

X = data[['N','P','K','temperature','humidity','ph','rainfall']]

scaler = StandardScaler()

scaler.fit(X)

with open("crop_scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("crop_scaler.pkl created successfully!")