import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

# =========================
# 📂 Load Training Data
# =========================
train_df = pd.read_csv("E:/ETC_Datasets/processed_data/train_ready.csv")

print("✅ Dataset Loaded Successfully!")
print(f"Total Rows: {len(train_df)}")
print(f"Total Columns: {len(train_df.columns)}\n")

print("📊 Columns in training dataset:")
print(train_df.columns.tolist())
print("\n🔍 Preview of Data:")
print(train_df.head())

# =========================
# 🧠 Define Features & Target
# =========================
target_col = "Tumor Type"   # Keep target unencoded
X_train = train_df.drop(columns=[target_col])
y_train = train_df[target_col]

# Display number of features
print("\n📈 Total Features (after dropping target):", X_train.shape[1])
print("🧩 Feature Names:\n", list(X_train.columns))

# =========================
# 🎯 Encode Target Labels
# (Only encode target for model training)
# =========================
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)

# =========================
# 🌳 Train Random Forest Model
# =========================
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)
model.fit(X_train, y_train_encoded)

print("\n✅ Model Training Complete!")

# =========================
# 📊 Evaluate Model Performance
# =========================
y_train_pred = model.predict(X_train)
train_accuracy = accuracy_score(y_train_encoded, y_train_pred)

print(f"\n🏁 Training Accuracy: {train_accuracy * 100:.2f}%")
print("\n📈 Classification Report:\n", classification_report(y_train_encoded, y_train_pred))
print("\n🧩 Confusion Matrix:\n", confusion_matrix(y_train_encoded, y_train_pred))

# =========================
# 💾 Save Model Artifacts
# =========================
os.makedirs("E:/ETC_Datasets/processed_data", exist_ok=True)

joblib.dump(model, "E:/ETC_Datasets/processed_data/cancer_subtype_model.pkl")
joblib.dump(list(X_train.columns), "E:/ETC_Datasets/processed_data/feature_names.pkl")
joblib.dump(label_encoder, "E:/ETC_Datasets/processed_data/label_encoder.pkl")

print("\n💾 Model, Feature Names, and Label Encoder saved successfully!")

# =========================
# 💡 Save Training Accuracy
# =========================
with open("E:/ETC_Datasets/processed_data/train_accuracy.txt", "w") as f:
    f.write(str(train_accuracy))

print(f"\n🎯 Final Training Accuracy: {train_accuracy * 100:.2f}%")
