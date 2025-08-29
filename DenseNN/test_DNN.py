import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from tensorflow.keras.models import load_model
import seaborn as sns
import matplotlib.pyplot as plt

# -------------------------------
# 1. Load model & preprocessors
# -------------------------------
model = load_model("E:/ETC_Datasets/processed_data/dense_model_v2.h5")
scaler = joblib.load("E:/ETC_Datasets/processed_data/dense_scaler_v2.pkl")
label_encoder = joblib.load("E:/ETC_Datasets/processed_data/dense_label_encoder_v2.pkl")

# -------------------------------
# 2. Load test dataset
# -------------------------------
data = pd.read_csv("E:/ETC_Datasets/imputed_dataset.csv")

# Identify categorical columns (excluding target)
categorical_cols = data.select_dtypes(include=["object"]).columns.tolist()
if "Subtype" in categorical_cols:
    categorical_cols.remove("Subtype")

# Encode categorical features
for col in categorical_cols:
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col].astype(str))

# Features & Target
X = data.drop("Subtype", axis=1).values
y = data["Subtype"].values
y_encoded = label_encoder.transform(y)

# Normalize using same scaler
X_scaled = scaler.transform(X)

# -------------------------------
# 3. Make predictions
# -------------------------------
y_pred_prob = model.predict(X_scaled)
y_pred = np.argmax(y_pred_prob, axis=1)

# -------------------------------
# 4. Evaluate
# -------------------------------
acc = accuracy_score(y_encoded, y_pred)
print(f"\n✅ Test Accuracy: {acc:.4f}")

print("\n📊 Classification Report (Test Data):")
print(classification_report(y_encoded, y_pred, target_names=label_encoder.classes_))

# Confusion Matrix
cm = confusion_matrix(y_encoded, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Test Data")
plt.show()
