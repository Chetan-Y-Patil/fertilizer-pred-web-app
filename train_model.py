import os
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


CSV_PATH = "fertilizer_training_dataset_3000(new) (1).csv"
MODEL_FILE = "fertilizer_model.pkl"
ENCODER_FILE = "label_encoder.pkl"


def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Dataset not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    # Clean strings
    for col in ["Soil_color", "Crop", "Fertilizer"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # Normalize soil color values to app's 3 choices
    df.loc[df["Soil_color"].str.lower().str.contains("reddish"), "Soil_color"] = "Red"

    allowed_soil = ["Dark Brown", "Black", "Red"]
    soil_color_map = {"Dark Brown": 0, "Black": 1, "Red": 2}

    allowed_crops = ["Wheat", "Sugarcane", "Urad", "Jowar", "Groundnut", "Tur", "Cotton"]
    crop_map = {"Wheat": 0, "Sugarcane": 1, "Urad": 2, "Jowar": 3, "Groundnut": 4, "Tur": 5, "Cotton": 6}

    # Filter rows to those supported by the app UI
    df = df[df["Soil_color"].isin(allowed_soil)]
    df = df[df["Crop"].isin(allowed_crops)]

    # Coerce numeric columns
    num_cols = ["Nitrogen", "Phosphorus", "Potassium", "pH", "Rainfall", "Temperature"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=num_cols + ["Soil_color", "Crop", "Fertilizer"]).copy()

    # Build features in the SAME order as app.py uses
    soil_code = df["Soil_color"].map(soil_color_map).astype(float)
    crop_code = df["Crop"].map(crop_map).astype(float)

    X = np.column_stack([
        soil_code.values,
        df["Nitrogen"].values,
        df["Phosphorus"].values,
        df["Potassium"].values,
        df["pH"].values,
        df["Rainfall"].values,
        df["Temperature"].values,
        crop_code.values,
    ])

    y = df["Fertilizer"].astype(str).values

    # Encode labels so app can inverse_transform later
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    try:
        report = classification_report(y_test, y_pred, target_names=label_encoder.classes_)
        print(report)
    except Exception:
        pass

    joblib.dump(model, MODEL_FILE)
    joblib.dump(label_encoder, ENCODER_FILE)
    print(f"Saved model to {MODEL_FILE} and label encoder to {ENCODER_FILE}")


if __name__ == "__main__":
    main()


