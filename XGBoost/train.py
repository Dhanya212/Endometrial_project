import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# Load training data
train_df = pd.read_csv("E:/ETC_Datasets/processed_data/train.csv")
X_train = train_df.drop("Subtype", axis=1)
y_train = train_df["Subtype"]

# Encode labels
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Define XGBoost model (no early stopping)
model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    use_label_encoder=False
)

# Train model
print("🚀 Training XGBoost model...")
model.fit(X_train_scaled, y_train_encoded, verbose=True)

# Evaluate on training set itself (since no val set here)
y_train_pred = model.predict(X_train_scaled)
print("\n🎯 Training Accuracy:", accuracy_score(y_train_encoded, y_train_pred))
print("\n📊 Classification Report:\n", classification_report(y_train_encoded, y_train_pred))

# Save artifacts
joblib.dump(model, "processed_data/cancer_subtype_model_xgb.pkl")
joblib.dump(scaler, "processed_data/scaler_xgb.pkl")
joblib.dump(label_encoder, "processed_data/label_encoder_xgb.pkl")
joblib.dump(X_train.columns.tolist(), "processed_data/feature_names_xgb.pkl")

print("\n✅ Model, Scaler, Encoder, and Feature Names saved successfully!")
