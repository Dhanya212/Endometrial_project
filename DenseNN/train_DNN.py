import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
import joblib

# Load dataset
data = pd.read_csv("E:/ETC_Datasets/imputed_dataset.csv")

# Identify categorical columns (excluding target)
categorical_cols = data.select_dtypes(include=["object"]).columns.tolist()
if "Subtype" in categorical_cols:
    categorical_cols.remove("Subtype")

# Encode categorical features
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col].astype(str))

# Features & Target
X = data.drop("Subtype", axis=1).values
y = data["Subtype"].values

# Encode target labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
y_cat = to_categorical(y_encoded)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.2, random_state=42, stratify=y_encoded
)

# Normalize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(f"✅ Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# Compute class weights (for imbalance handling)
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_encoded),
    y=y_encoded
)
class_weights = dict(enumerate(class_weights))
print("✅ Class Weights:", class_weights)

# Build Dense Neural Network
model = Sequential([
    Dense(128, activation="relu", input_shape=(X_train.shape[1],)),
    BatchNormalization(),
    Dropout(0.3),

    Dense(64, activation="relu"),
    BatchNormalization(),
    Dropout(0.3),

    Dense(32, activation="relu"),
    Dropout(0.2),

    Dense(y_cat.shape[1], activation="softmax")
])

# Compile model
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# Callbacks
lr_scheduler = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5)
early_stop = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

# Train model
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=16,
    class_weight=class_weights,
    callbacks=[lr_scheduler, early_stop],
    verbose=1
)

# Evaluate on training set
train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
print(f"\n✅ Final Training Accuracy: {train_acc:.4f}")

# Evaluate on validation set (last 20% of training split)
val_split_index = int(0.8 * len(X_train))
val_loss, val_acc = model.evaluate(X_train[val_split_index:], y_train[val_split_index:], verbose=0)
print(f"✅ Final Validation Accuracy: {val_acc:.4f}")

# Classification report on training set
y_train_pred = model.predict(X_train)
y_train_pred_classes = np.argmax(y_train_pred, axis=1)
y_train_true_classes = np.argmax(y_train, axis=1)

print("\n📊 Classification Report (Train):")
print(classification_report(y_train_true_classes, y_train_pred_classes, target_names=label_encoder.classes_))

# Save model + preprocessors
model.save("E:/ETC_Datasets/processed_data/dense_model_v2.h5")
joblib.dump(scaler, "E:/ETC_Datasets/processed_data/dense_scaler_v2.pkl")
joblib.dump(label_encoder, "E:/ETC_Datasets/processed_data/dense_label_encoder_v2.pkl")

print("\n✅ Dense model trained, evaluated, and saved successfully!")
