import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# =========================
# Load saved artifacts
# =========================
model = joblib.load("E:/ETC_Datasets/processed_data/cancer_subtype_model.pkl")
scaler = joblib.load("E:/ETC_Datasets/processed_data/scaler.pkl")
feature_names = joblib.load("E:/ETC_Datasets/processed_data/feature_names.pkl")
label_encoder = joblib.load("E:/ETC_Datasets/processed_data/label_encoder.pkl")

print("✅ Model, Scaler, Feature Names, and Label Encoder loaded successfully!")

# =========================
# Load Test Data
# =========================
test_df = pd.read_csv("E:/ETC_Datasets/processed_data/test.csv")

# Separate features & labels
X_test = test_df.drop("Subtype", axis=1)
y_true = test_df["Subtype"]

# Ensure correct feature order
X_test = X_test[feature_names]

# Scale features
X_test_scaled = scaler.transform(X_test)

# =========================
# Predictions
# =========================
y_pred_encoded = model.predict(X_test_scaled)

# Decode labels back to original subtype names
y_pred = label_encoder.inverse_transform(y_pred_encoded)

# Evaluation
print("\n✅ Predictions complete!")
print("Accuracy:", accuracy_score(y_true, y_pred))
print("\nClassification Report:\n", classification_report(y_true, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_true, y_pred))

# =========================
# Save results
# =========================
test_df["Predicted_Subtype"] = y_pred
test_df.to_csv("processed_data/predictions.csv", index=False)

print("📂 Predictions saved to: processed_data/predictions.csv")
