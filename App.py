from flask import Flask, render_template, request
import pandas as pd
from sklearn.naive_bayes import BernoulliNB
from imblearn.over_sampling import SMOTE
import joblib
import os
import csv
from datetime import datetime
import numpy as np
from sklearn.metrics import accuracy_score
from scipy.special import softmax

app = Flask(__name__)

# ========== Path configurations ==========

DATA_PATH = r"C:\Users\KHADILKAR\OneDrive\ドキュメント\OneDrive\Desktop\PROJECT_1\updated_disease_symptom_data.csv"
MODEL_PATH = r"C:\Users\KHADILKAR\OneDrive\ドキュメント\OneDrive\Desktop\PROJECT_1\models\health_model.pkl"
HISTORY_PATH = r"C:\Users\KHADILKAR\OneDrive\ドキュメント\OneDrive\Desktop\PROJECT_1\data\prediction_history.csv"

# Ensure history file exists
if not os.path.exists(HISTORY_PATH):
    with open(HISTORY_PATH, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Symptoms", "Primary Disease", "Probability", "Other Predictions"])

# ========== Data loading with SMOTE ==========

def load_data(file_path):
    data = pd.read_csv(file_path)
    symptoms = data.columns[:-1].tolist()
    X = data[symptoms]
    y = data['Disease']
    
    # Handle class imbalance
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    
    return X_resampled, y_resampled, symptoms

try:
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
    
    X, y, all_symptoms = load_data(DATA_PATH)
    
    # ========== Model loading and training ==========

    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    else:
        model = BernoulliNB()
        model.fit(X, y)
        joblib.dump(model, MODEL_PATH)
    
    # ========== Model Accuracy Check ==========

    y_pred = model.predict(X)
    print("Model Accuracy:", accuracy_score(y, y_pred))
    
except Exception as e:
    print(f"Initialization Error: {str(e)}")
    exit(1)

@app.route('/')
def home():
    return render_template('index.html', symptoms=all_symptoms)

@app.route('/predict', methods=['POST'])
def predict():
    selected_symptoms = request.form.getlist('symptoms')

    if len(selected_symptoms) < 3:
        return render_template('index.html', 
                             symptoms=all_symptoms,
                             error="Please select at least 3 symptoms")

    input_data = [1 if s in selected_symptoms else 0 for s in all_symptoms]
    
    # ========== Debugging: Print raw probabilities ==========

    probs = model.predict_proba([input_data])[0]
    print("Raw Probabilities:", list(zip(model.classes_, probs)))  # Debugging line

    # ========== Apply Softmax Scaling ==========

    scaled_probs = softmax(probs)  # Using softmax to ensure probabilities sum to 1 and vary meaningfully

    # ========== Processing Predictions ==========

    processed = [
        (disease, round(prob * 100, 2))  # Scale probabilities to percentage for better understanding
        for disease, prob in zip(model.classes_, scaled_probs)
    ]
    
    # ========== Top 3 predictions ==========

    top_diseases = sorted(processed, key=lambda x: (x[1], x[0]), reverse=True)[:3]

    if not top_diseases or all(prob == 0 for _, prob in top_diseases):
        return render_template('result.html', message="No confident prediction available")
    
    # ========== History logging ==========

    try:
        with open(HISTORY_PATH, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                             ", ".join(selected_symptoms),
                             top_diseases[0][0],
                             top_diseases[0][1],
                             "; ".join([f"{d} ({p}%)" for d, p in top_diseases[1:]])])
    except PermissionError:
        print("Error: Permission denied when writing to prediction history file.")
    
    return render_template('result.html', diseases=top_diseases)

@app.route('/history')
def history():
    try:
        with open(HISTORY_PATH, 'r') as f:
            reader = csv.reader(f)
            history_data = list(reader)
        return render_template('history.html', history=history_data[1:])  # Exclude headers
    except FileNotFoundError:
        return render_template('history.html', error="No history available")

if __name__ == '__main__':
    app.run(debug=True)
