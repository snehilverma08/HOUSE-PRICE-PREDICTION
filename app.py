# app.py
import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import pandas as pd
import os
import traceback

# Load model
MODEL_PATH = "model.pkl"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("model.pkl not found. Run model_train.py first to create model.pkl")

model = joblib.load(MODEL_PATH)

# Prepare lists for dropdowns (should match training data values)
# If you used a different set of cities/values in training, update these lists to match exactly.
LOCATIONS = [
    "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai",
    "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Lucknow",
    "Surat", "Indore", "Nagpur", "Chandigarh", "Kochi"
]

FURNISH_OPTIONS = ["Furnished", "Semi-Furnished", "Unfurnished"]

def safe_float(s):
    try:
        return float(str(s).strip())
    except:
        return None

def safe_int(s):
    try:
        return int(float(str(s).strip()))
    except:
        return None

def predict_price():
    # Clear previous result text
    result_label.config(text="", fg="black")
    # Read inputs
    loc = location_var.get().strip()
    area = area_var.get().strip()
    beds = bed_var.get().strip()
    furn = furnish_var.get().strip()

    # Validation
    if not loc:
        result_label.config(text="Error: Choose a location.")
        return
    if loc not in LOCATIONS:
        result_label.config(text="Error: Location not in allowed list.")
        return

    area_val = safe_float(area)
    if area_val is None or area_val <= 0:
        result_label.config(text="Error: Area must be a positive number.")
        return

    beds_val = safe_int(beds)
    if beds_val is None or beds_val <= 0:
        result_label.config(text="Error: Bedrooms must be a positive integer.")
        return

    if not furn:
        result_label.config(text="Error: Choose furnishing option.")
        return
    if furn not in FURNISH_OPTIONS:
        result_label.config(text="Error: Furnishing option invalid.")
        return

    # Build DataFrame with exact feature names used during training
    input_df = pd.DataFrame([{
        "Location": loc,
        "Size_sqft": area_val,
        "Rooms": beds_val,
        "Furnishing": furn
    }])

    # Predict
    try:
        pred = model.predict(input_df)[0]
        # Format number with commas and round
        display = f"Estimated Price: ₹ {int(round(pred)):,}"
        result_label.config(text=display, fg="green")
    except Exception as e:
        # print full traceback to console (helpful when debugging)
        traceback.print_exc()
        result_label.config(text="Error: Model prediction failed. See console.")
        messagebox.showerror("Prediction Error", f"Prediction failed:\n{e}")

# Build GUI
root = tk.Tk()
root.title("House Price Prediction (India)")
root.geometry("420x420")
root.resizable(False, False)

frame = tk.Frame(root, padx=12, pady=12)
frame.pack(fill="both", expand=True)

tk.Label(frame, text="Location", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0,4))
location_var = tk.StringVar()
loc_combo = ttk.Combobox(frame, textvariable=location_var, values=LOCATIONS, state="readonly")
loc_combo.pack(fill="x")
loc_combo.set(LOCATIONS[0])  # default

tk.Label(frame, text="Area (sqft)", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(10,4))
area_var = tk.StringVar()
area_entry = ttk.Entry(frame, textvariable=area_var)
area_entry.pack(fill="x")
area_entry.insert(0, "1200")

tk.Label(frame, text="Bedrooms", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(10,4))
bed_var = tk.StringVar()
bed_combo = ttk.Combobox(frame, textvariable=bed_var, values=[1,2,3,4,5], state="readonly")
bed_combo.pack(fill="x")
bed_combo.set(3)

tk.Label(frame, text="Furnishing", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(10,4))
furnish_var = tk.StringVar()
furn_combo = ttk.Combobox(frame, textvariable=furnish_var, values=FURNISH_OPTIONS, state="readonly")
furn_combo.pack(fill="x")
furn_combo.set(FURNISH_OPTIONS[0])

result_label = tk.Label(frame, text="", font=("Segoe UI", 12))
result_label.pack(pady=18)

predict_btn = ttk.Button(frame, text="Predict Price", command=predict_price)
predict_btn.pack(pady=6)

# Helpful note (shows exact feature names to the user)
note = tk.Label(frame, text="(Model features: Location, Size_sqft, Rooms, Furnishing)", font=("Segoe UI", 8), fg="gray")
note.pack(anchor="w", pady=(12,0))

root.mainloop()
