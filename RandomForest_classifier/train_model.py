import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

# =========================
# Load Training Data
# =========================
train_df = pd.read_csv("E:/ETC_Datasets/processed_data/train.csv")

print("Columns in training dataset:", train_df.columns.tolist())
print(train_df.head())

# =========================
# Features & Target
# =========================
X_train = train_df.drop("Subtype", axis=1)
y_train = train_df["Subtype"]

# Save feature names
feature_names = list(X_train.columns)

# Encode target labels
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# =========================
# Train Model
# =========================
model = RandomForestClassifier(random_state=42)
model.fit(X_train_scaled, y_train_encoded)

print("✅ Model training complete!")

# =========================
# Save Artifacts
# =========================
os.makedirs("processed_data", exist_ok=True)

joblib.dump(model, "processed_data/cancer_subtype_model.pkl")
joblib.dump(scaler, "processed_data/scaler.pkl")
joblib.dump(feature_names, "processed_data/feature_names.pkl")
joblib.dump(label_encoder, "processed_data/label_encoder.pkl")

print("✅ Model, Scaler, Feature Names, and Label Encoder saved successfully!")
