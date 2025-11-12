import pandas as pd
import numpy as np
import pickle
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
import os

# --- Configuration (SIMPLE PATHS) ---
# We look for the files in the same folder as this script.
DATA_FILE = '5.urldata.csv'
MODEL_FILE = 'XGBoostClassifier.pickle.dat'

print("--- Starting Model Retraining ---")

# --- 1. Load Data ---
try:
    # Check if data file exists
    if not os.path.exists(DATA_FILE):
        print(f"ERROR: Data file not found at '{DATA_FILE}'")
        print("Please make sure '5.urldata.csv' is in the same folder as 'retrain.py'.")
        exit()
        
    data = pd.read_csv(DATA_FILE)
    print(f"Data loaded successfully from {DATA_FILE}")
    
    # Drop the 'Domain' column as it's not needed for the model
    if 'Domain' in data.columns:
        data = data.drop(['Domain'], axis=1).copy()

    # Shuffle the data
    data = data.sample(frac=1, random_state=12).reset_index(drop=True)

    # Separate features (X) and target (y)
    y = data['Label']
    X = data.drop('Label', axis=1)

    # Split the dataset (80-20 split)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=12)

    # --- 2. Train XGBoost Classifier ---
    print("Training XGBoost Classifier...")
    # Use settings that match the original project
    xgb = XGBClassifier(learning_rate=0.4, max_depth=7, use_label_encoder=False, eval_metric='logloss', random_state=12)
    
    xgb.fit(X_train, y_train)
    print("Training complete.")

    # --- 3. Save the Trained Model ---
    pickle.dump(xgb, open(MODEL_FILE, "wb"))
    
    print(f"\nSUCCESS: New model saved to {MODEL_FILE}. The old file has been overwritten.")

except FileNotFoundError:
    print(f"ERROR: Could not find the data file '{DATA_FILE}'.")
    print("Please make sure '5.urldata.csv' is in the same folder as 'retrain.py'.")
except Exception as e:
    print(f"An error occurred: {e}")