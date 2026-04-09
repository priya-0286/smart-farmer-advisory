print("TRAINING FILE STARTED")

# ==============================
# IMPORT LIBRARIES
# ==============================
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# ==============================
# LOAD DATASET
# ==============================
data = pd.read_csv("crop_data.csv")

print("Dataset loaded")
print("Columns:", data.columns)

# ==============================
# FEATURES AND TARGET
# ==============================
X = data[['N','P','K','temperature','humidity','ph','rainfall']]
y = data['crop']

# ==============================
# TRAIN TEST SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Data split completed")

# ==============================
# FEATURE SCALING
# ==============================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Scaling completed")

# ==============================
# TRAIN MODEL
# ==============================
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train_scaled, y_train)

print("Model training completed")

# ==============================
# MODEL ACCURACY
# ==============================
accuracy = model.score(X_test_scaled, y_test)
print("Model Accuracy:", accuracy)

# ==============================
# SAVE MODEL
# ==============================
with open("crop_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("crop_model.pkl saved successfully")

# ==============================
# SAVE SCALER
# ==============================
with open("crop_scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("crop_scaler.pkl saved successfully")

# ==============================
# FINISHED
# ==============================
print("Training finished successfully!")