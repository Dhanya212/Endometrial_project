import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
import joblib

# Load training dataset
train_df = pd.read_csv("E:/ETC_Datasets/processed_data/train.csv")

# Separate features and target
X_train = train_df.drop("Subtype", axis=1).values
y_train = train_df["Subtype"].values

# Encode target labels
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_train_cat = to_categorical(y_train_encoded)  # one-hot encoding for softmax

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

print(f"✅ Training set size: {X_train_scaled.shape}, Target size: {y_train_cat.shape}")

# Build dense neural network
model = Sequential([
    Dense(64, activation="relu", input_shape=(X_train_scaled.shape[1],)),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.2),
    Dense(y_train_cat.shape[1], activation="softmax")  # output = num classes
])

# Compile model
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# Train
history = model.fit(
    X_train_scaled, y_train_cat,
    validation_split=0.2,
    epochs=50,
    batch_size=16,
    verbose=1
)

# Save model + preprocessors
model.save("processed_data/dense_model.h5")
joblib.dump(scaler, "processed_data/dense_scaler.pkl")
joblib.dump(label_encoder, "processed_data/dense_label_encoder.pkl")

print("✅ Dense model trained and saved!")
