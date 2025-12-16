from flask import Flask, render_template, request
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
import numpy as np
import joblib
import os
import csv
from datetime import datetime

app = Flask(__name__)

# Define file paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = "C:\Users\KHADILKAR\OneDrive\ドキュメント\OneDrive\Desktop\Project Folder\updated_disease_symptom_data.csv"
MODEL_DIR = os.path.join(BASE_DIR, "models")
HISTORY_FILE ="C:\Users\KHADILKAR\OneDrive\ドキュメント\OneDrive\Desktop\Project Folder\predicted_disease.xlsx"
# Ensure necessary directories exist
os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Load dataset
def load_data(file_path):
    try:
        data = pd.read_csv(file_path)
        symptoms = data.columns[:-1].tolist()
        X = data[symptoms].astype(int)
        y = data['Disease']
        return X, y, symptoms
    except FileNotFoundError:
        print(f"❌ Error: Dataset file not found at {file_path}. Please check the path.")
        exit()

X, y, all_symptoms = load_data(DATASET_PATH)

# Split data for training/testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Apply feature scaling
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Handle imbalanced data
smote = SMOTE()
X_train, y_train = smote.fit_resample(X_train, y_train)

# Model file paths
rf_model_file = os.path.join(MODEL_DIR, "health_rf_model.pkl")
nb_model_file = os.path.join(MODEL_DIR, "health_nb_model.pkl")
accuracy_file = os.path.join(MODEL_DIR, "model_accuracy.txt")
rf_accuracy, nb_accuracy = 0, 0

if os.path.exists(rf_model_file) and os.path.exists(nb_model_file) and os.path.exists(accuracy_file):
    rf_model = joblib.load(rf_model_file)
    nb_model = joblib.load(nb_model_file)
    with open(accuracy_file, "r") as f:
        lines = f.readlines()
        rf_accuracy = float(lines[0].strip())
        nb_accuracy = float(lines[1].strip())
    print("✅ Models loaded from file!")
else:
    # Train Random Forest Model
    rf_model = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_accuracy = accuracy_score(y_test, rf_model.predict(X_test))
    joblib.dump(rf_model, rf_model_file)

    # Train Naive Bayes Model
    nb_model = GaussianNB()
    nb_model.fit(X_train, y_train)
    nb_accuracy = accuracy_score(y_test, nb_model.predict(X_test))
    joblib.dump(nb_model, nb_model_file)

    # Save accuracies
    with open(accuracy_file, "w") as f:
        f.write(f"{rf_accuracy}\n{nb_accuracy}")

    print(f"✅ Random Forest Accuracy: {rf_accuracy:.2f}")
    print(f"✅ Naive Bayes Accuracy: {nb_accuracy:.2f}")

# Choose the best model based on accuracy
model = rf_model if rf_accuracy > nb_accuracy else nb_model

@app.route('/')
def home():
    return render_template('index.html', symptoms=all_symptoms)

@app.route('/predict', methods=['POST'])
def predict():
    selected_symptoms = request.form.getlist('symptoms')
    input_data = [1 if symptom in selected_symptoms else 0 for symptom in all_symptoms]
    input_df = pd.DataFrame([input_data], columns=all_symptoms)
    input_df = scaler.transform(input_df)
    
    probabilities = model.predict_proba(input_df)[0]
    disease_probabilities = list(zip(model.classes_, probabilities))
    top_diseases = sorted(disease_probabilities, key=lambda x: x[1], reverse=True)[:3]
    formatted_diseases = [(disease, round(prob * 100, 2)) for disease, prob in top_diseases]

    with open(HISTORY_FILE, "a+", newline="") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(["Timestamp", "Selected Symptoms", "Top Disease", "Probability (%)", "Other Diseases"])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ", ".join(selected_symptoms),
            formatted_diseases[0][0],
            formatted_diseases[0][1],
            ", ".join([f"{disease} ({prob}%)" for disease, prob in formatted_diseases[1:]])
        ])

    suggestions = f"Based on your symptoms, {formatted_diseases[0][0]} is most likely. Please consult a doctor for confirmation."
    return render_template('result.html', diseases=formatted_diseases, suggestions=suggestions)

@app.route('/history')
def history():
    history_file = "C:\Users\KHADILKAR\OneDrive\ドキュメント\OneDrive\Desktop\Project Folder\predicted_disease.xlsx"
    history_data = []
    
    try:
        with open(history_file, newline="", encoding="utf-8", errors="replace") as file:  
            reader = csv.DictReader(file)
            history_data = [row for row in reader]
    except FileNotFoundError:
        history_data = [{"Timestamp": "No data", "Selected Symptoms": "No data", "Top Disease": "No data", "Probability (%)": "No data", "Other Diseases": "No data"}]
    except UnicodeDecodeError:
        return "❌ Error: Unable to decode CSV file. Please save the file in UTF-8 format manually."

    return render_template('history.html', history=history_data)
