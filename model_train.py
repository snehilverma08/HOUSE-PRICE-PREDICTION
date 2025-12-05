# model_train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
import joblib
import sys

def main():
    # Load dataset
    try:
        df = pd.read_csv("india_house_data.csv")
    except FileNotFoundError:
        print("ERROR: india_house_data.csv not found. Put the CSV in the same folder as this script.")
        sys.exit(1)

    # Check required columns
    required_cols = {"Location", "Size_sqft", "Rooms", "Furnishing", "Price_INR"}
    missing = required_cols - set(df.columns)
    if missing:
        print(f"ERROR: Missing columns in CSV: {missing}")
        sys.exit(1)

    # Prepare X and y
    X = df[["Location", "Size_sqft", "Rooms", "Furnishing"]]
    y = df["Price_INR"]

    # Basic cleaning: drop rows with missing critical values
    Xy = pd.concat([X, y], axis=1).dropna()
    X = Xy[["Location", "Size_sqft", "Rooms", "Furnishing"]]
    y = Xy["Price_INR"]

    # Preprocessing
    categorical = ["Location", "Furnishing"]
    numeric = ["Size_sqft", "Rooms"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", "passthrough", numeric)
        ]
    )

    # Model pipeline
    model = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("rf", RandomForestRegressor(n_estimators=200, random_state=42))
    ])

    # Train/test split (optional; model is trained on training portion)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training model...")
    model.fit(X_train, y_train)
    print("Training finished.")

    # Save model
    joblib.dump(model, "model.pkl")
    print("Saved trained model to model.pkl")

if __name__ == "__main__":
    main()
