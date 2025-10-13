import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ===============================
# Load Imputed Dataset (Unnormalized)
# ===============================
df = pd.read_csv("E:/ETC_Datasets/datasets/imputed_dataset.csv")
print("✅ Loaded dataset with shape:", df.shape)

# ===============================
# Define Target and Features
# ===============================
target_col = "Tumor Type"   # Keep unencoded
X = df.drop(columns=[target_col])
y = df[target_col]

# ===============================
# Identify Feature Types
# ===============================
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

print(f"\n📊 Categorical columns to encode: {categorical_cols}")
print(f"🔢 Numeric columns to scale: {numeric_cols}")

# ===============================
# Encode Categorical Features
# ===============================
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

print("✅ All categorical features encoded.")

# ===============================
# Scale Numeric Features
# ===============================
scaler = StandardScaler()
X[numeric_cols] = scaler.fit_transform(X[numeric_cols])
print("✅ Numeric features scaled successfully.")

# ===============================
# Combine Encoded & Scaled Features
# ===============================
processed_df = X.copy()
processed_df[target_col] = y  # Keep target unencoded

# ===============================
# Split Dataset (80% Train / 20% Test)
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    processed_df.drop(columns=[target_col]),
    processed_df[target_col],
    test_size=0.2,
    random_state=42,
    stratify=processed_df[target_col]
)

train_df = X_train.copy()
train_df[target_col] = y_train

test_df = X_test.copy()
test_df[target_col] = y_test

# ===============================
# Save Processed Data
# ===============================
train_df.to_csv("E:/ETC_Datasets/processed_data/train_ready.csv", index=False)
test_df.to_csv("E:/ETC_Datasets/processed_data/test_ready.csv", index=False)

print("\n🎯 Preprocessing complete and files saved successfully!")
print(f"Training set shape: {train_df.shape}")
print(f"Testing set shape: {test_df.shape}")

# Optional: Save encoders & scaler for future use (during prediction)
import joblib
joblib.dump(label_encoders, "E:/ETC_Datasets/processed_data/label_encoders.pkl")
joblib.dump(scaler, "E:/ETC_Datasets/processed_data/scaler.pkl")
print("\n💾 Encoders and Scaler saved for later use.")
