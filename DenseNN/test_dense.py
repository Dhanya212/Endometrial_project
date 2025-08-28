import pandas as pd
import joblib
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, accuracy_score

# Load saved artifacts
model = load_model("E:/ETC_Datasets/processed_data/dense_model.h5")
scaler = joblib.load("E:/ETC_Datasets/processed_data/dense_scaler.pkl")
label_encoder = joblib.load("E:/ETC_Datasets/processed_data/dense_label_encoder.pkl")

# Load test data
test_df = pd.read_csv("E:/ETC_Datasets/processed_data/test.csv")

X_test = test_df.drop("Subtype", axis=1).values
y_test = test_df["Subtype"].values

# Scale features
X_test_scaled = scaler.transform(X_test)

# Predict
y_pred_probs = model.predict(X_test_scaled)
y_pred_encoded = np.argmax(y_pred_probs, axis=1)
y_pred_labels = label_encoder.inverse_transform(y_pred_encoded)

# Evaluate
acc = accuracy_score(y_test, y_pred_labels)
print(f"🎯 Test Accuracy: {acc:.4f}")
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred_labels))

# Save predictions
test_df["Predicted_Subtype"] = y_pred_labels
test_df.to_csv("processed_data/predictions_dense.csv", index=False)
print("📂 Predictions saved to processed_data/predictions_dense.csv")
