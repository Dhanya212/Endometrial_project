import pandas as pd
from sklearn.model_selection import train_test_split

# Load the imputed dataset
df = pd.read_csv("E:\ETC_Datasets\processed_data\imputed_normalized.csv")

print("✅ Loaded dataset with shape:", df.shape)

# Define features (X) and target (y)
X = df.drop("Subtype", axis=1)
y = df["Subtype"]

# Train-test split (change test_size to 0.2 for 80/20 OR 0.4 for 60/40)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Merge back features and target for saving
train_df = X_train.copy()
train_df["Subtype"] = y_train

test_df = X_test.copy()
test_df["Subtype"] = y_test

# Save files
train_df.to_csv("processed_data/train.csv", index=False)
test_df.to_csv("processed_data/test.csv", index=False)

print("✅ Train and Test sets saved successfully!")
print("Training set shape:", train_df.shape)
print("Testing set shape:", test_df.shape)
