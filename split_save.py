#%%
# split_and_save.py  (run once)
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

df = pd.read_csv("datasets/Crop_recommendation.csv")
X = df.drop(columns=["label"])
y = df["label"]

# canonical split (use a fixed random_state)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# optional: save a scaler (useful for linear/NN models)
scaler = StandardScaler()
scaler.fit(X_train)   # fit only on train

# label encoder for multiclass consistency
le = LabelEncoder()
le.fit(y)   # fit on all labels so mapping is stable

# save everything
joblib.dump({"X_train": X_train, "X_test": X_test,
             "y_train": y_train, "y_test": y_test},
            "data_split.joblib")

joblib.dump(scaler, "scaler.joblib")
joblib.dump(le, "label_encoder.joblib")

print("Saved canonical split + scaler + label encoder.")
