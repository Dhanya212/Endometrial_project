import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =========================
# 💾 Load Model Artifacts
# =========================
try:
    model = joblib.load("E:/ETC_Datasets/processed_data/cancer_subtype_model.pkl")
    scaler = joblib.load("E:/ETC_Datasets/processed_data/scaler.pkl")
    feature_names = joblib.load("E:/ETC_Datasets/processed_data/feature_names.pkl") # Load the feature list
    label_encoder_target = joblib.load("E:/ETC_Datasets/processed_data/label_encoder.pkl") # This is the target encoder
    label_encoders_features = joblib.load("E:/ETC_Datasets/processed_data/label_encoders.pkl") # This is for the features
    print("✅ Model, Scaler, and Encoders loaded successfully!")
except Exception as e:
    print(f"Error loading model artifacts: {e}")
    exit()

# =========================
# 📂 Load Test Data
# =========================
test_df = pd.read_csv("E:/ETC_Datasets/processed_data/test_ready.csv")
print(f"📊 Test Data Loaded: {len(test_df)} samples, {len(test_df.columns)} columns")

# =========================
# 🧠 Define Target and Features
# =========================
target_col = "Tumor Type"
X_test_with_target = test_df.copy() # Use a copy for manipulation

#  Define the Feature Set X_test correctly
# Drop the target column and any other non-feature columns (like 'Patient ID')
# Patient ID was likely dropped implicitly by the splitdataset code, but let's be explicit if it's there.
# Use the feature names saved during training to ensure consistency.
X_test = X_test_with_target.drop(columns=[target_col], errors='ignore')

#  Ensure the feature set matches the training set
# Select only the features that were used during training
# This is the most robust way to ensure feature consistency.
X_test = X_test[feature_names]

y_test = X_test_with_target[target_col]

# =========================
# Identify Feature Types (Re-run for the test set structure)
# =========================

categorical_cols = X_test.select_dtypes(include=["object"]).columns.tolist() # Should be empty now if fully encoded in splitdataset.py
numeric_cols = X_test.select_dtypes(include=["int64", "float64"]).columns.tolist()


numeric_cols_for_scaling = [col for col in feature_names if col not in label_encoders_features] # Categorical cols are in label_encoders_features keys

print(f"\n🔢 Numeric columns to scale: {numeric_cols_for_scaling}")


if numeric_cols_for_scaling:
    X_test[numeric_cols_for_scaling] = scaler.transform(X_test[numeric_cols_for_scaling])
    print("✅ Numeric features scaled successfully.")
else:
    print("⚠️ No numeric features to scale, or they are already scaled.")

# =========================
# 🎯 Encode Target Labels
# =========================
# Use the target label encoder saved from training_model.py
y_test_encoded = label_encoder_target.transform(y_test)

# =========================
# 🚀 Predict and Evaluate
# =========================
# Ensure the final X_test has the exact same columns and order as the training features
X_test_final = X_test[feature_names]

y_test_pred = model.predict(X_test_final)

# Decode predictions for better report readability (optional but good practice)
y_test_pred_decoded = label_encoder_target.inverse_transform(y_test_pred)

test_accuracy = accuracy_score(y_test_encoded, y_test_pred)

print(f"\n🏁 Test Accuracy: {test_accuracy * 100:.2f}%")
print("\n📈 Classification Report:\n", classification_report(y_test_encoded, y_test_pred, target_names=label_encoder_target.classes_))
print("\n🧩 Confusion Matrix:\n", confusion_matrix(y_test_encoded, y_test_pred))