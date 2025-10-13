import pandas as pd
import joblib
import os

# ===============================
# Load Trained Model and Tools
# ===============================
model_path = "E:/ETC_Datasets/processed_data/cancer_subtype_model.pkl"
scaler_path = "E:/ETC_Datasets/processed_data/scaler.pkl"
features_path = "E:/ETC_Datasets/processed_data/feature_names.pkl"
label_encoder_path = "E:/ETC_Datasets/processed_data/label_encoders.pkl" # This contains the feature encoders
target_encoder_path = "E:/ETC_Datasets/processed_data/label_encoder.pkl" # This contains the target encoder (not strictly needed for prediction)

try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    feature_names = joblib.load(features_path)
    label_encoders_features = joblib.load(label_encoder_path) # Dictionary of feature encoders
    label_encoder_target = joblib.load(target_encoder_path) # Target label encoder
    print("✅ Model, Scaler, Feature Names, and Label Encoders loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model artifacts: {e}")
    exit()

# ===============================
# Load Input CSV
# ===============================
input_file = input("\n📂 Enter path of input CSV file: ").strip()

if not os.path.exists(input_file):
    print("❌ File not found. Please check the path and try again.")
    exit()

df = pd.read_csv(input_file)
print(f"\n📊 Loaded input CSV with shape: {df.shape}")

# Drop columns not used as features in training (e.g., 'Patient ID' or target column if it exists)
# The `feature_names` list is the definitive list of columns needed.
X_new = df.copy()

# ==================================================
# 🛑 CRITICAL FIX 1: Encode Categorical Features
# ==================================================
categorical_cols = list(label_encoders_features.keys())
numeric_cols = [f for f in feature_names if f not in categorical_cols]

print(f"🔄 Encoding categorical columns: {categorical_cols}")
for col in categorical_cols:
    if col in X_new.columns:
        le = label_encoders_features[col]
        # Use .astype(str) to prevent issues with mixed types
        # Use transform, not fit_transform
        X_new[col] = le.transform(X_new[col].astype(str))
    else:
        # This handles the 'Feature names unseen' issue for categorical data
        print(f"⚠️ Warning: Categorical feature '{col}' not found in input data. Skipping encoding.")

print("✅ Categorical features encoded.")

# ==================================================
#  CRITICAL FIX 2: Isolate Numeric Columns for Scaling
# ==================================================
# Select only the features the model expects, and reorder them
X_new = X_new[feature_names]

# Separate the numeric data for scaling
X_numeric = X_new[numeric_cols].copy()

# ==================================================
#  CRITICAL FIX 3: Scale ONLY the Numeric Columns
# ==================================================
print(f"🔄 Scaling numeric columns: {numeric_cols}")
if not X_numeric.empty:
    # Scale the numeric features using the fitted scaler
    X_scaled_array = scaler.transform(X_numeric)
    
    # Put the scaled numeric features back into the DataFrame
    X_new[numeric_cols] = X_scaled_array

    # Now X_new contains both encoded categorical and scaled numeric features
    X_final = X_new.copy() 
    print("✅ Numeric features scaled.")
else:
    X_final = X_new.copy()

# ===============================
# Predict
# ===============================
# Ensure the final DataFrame has the exact column order as training
X_final = X_final[feature_names] 
y_pred_encoded = model.predict(X_final)
y_pred = label_encoder_target.inverse_transform(y_pred_encoded) # Use the target encoder

# ===============================
# Create and Save Predictions
# ===============================
results_df = df.copy() # Start with original data to retain all columns
results_df["Predicted_Subtype"] = y_pred

output_path = os.path.join(os.path.dirname(input_file), "predicted_subtypes.csv")
results_df.to_csv(output_path, index=False)

print("\n===========================================")
print("🎯 Predictions Complete!")
print(f"✅ Output saved to: {output_path}")
print("===========================================")
print(results_df[["Patient ID", "Predicted_Subtype"]].head())