import pandas as pd
import joblib
from sklearn.metrics import classification_report, accuracy_score

# Load saved artifacts
model = joblib.load("E:/ETC_Datasets/processed_data/cancer_subtype_model_xgb.pkl")
scaler = joblib.load("E:/ETC_Datasets/processed_data/scaler_xgb.pkl")
label_encoder = joblib.load("E:/ETC_Datasets/processed_data/label_encoder_xgb.pkl")
feature_names = joblib.load("E:/ETC_Datasets/processed_data/feature_names_xgb.pkl")

print("✅ Model, Scaler, and Encoder loaded successfully!")

# Load test dataset
test_df = pd.read_csv("E:/ETC_Datasets/processed_data/test.csv")

# Separate features and target (if available)
if "Subtype" in test_df.columns:
    X_test = test_df.drop("Subtype", axis=1)
    y_test = test_df["Subtype"]
else:
    X_test = test_df.copy()
    y_test = None

# Reorder columns to match training features
X_test = X_test[feature_names]

# Scale features
X_test_scaled = scaler.transform(X_test)

# Make predictions
y_pred_encoded = model.predict(X_test_scaled)
y_pred_labels = label_encoder.inverse_transform(y_pred_encoded)

# Add predictions to dataframe
test_df["Predicted_Subtype"] = y_pred_labels

print("✅ Predictions complete!")
print(test_df[["Predicted_Subtype"]].head())

# If ground truth is available, evaluate
if y_test is not None:
    y_test_encoded = label_encoder.transform(y_test)
    acc = accuracy_score(y_test_encoded, y_pred_encoded)
    print(f"🎯 Accuracy on Test Set: {acc:.4f}")
    print("\n📊 Classification Report:\n")
    print(classification_report(y_test_encoded, y_pred_encoded, target_names=label_encoder.classes_))

# Save predictions
test_df.to_csv("processed_data/predictions_xgb.csv", index=False)
print("📂 Predictions saved to: processed_data/predictions_xgb.csv")
