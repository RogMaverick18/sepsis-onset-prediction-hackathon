from flask import Flask, render_template, request
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os

app = Flask(__name__)
model = load_model("sepsis_prediction.h5")

# Features used for training (42 total)
features = ['Patient ID', 'Hour', 'HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp', 'EtCO2',
            'BaseExcess', 'HCO3', 'FiO2', 'pH', 'PaCO2', 'SaO2', 'AST', 'BUN',
            'Alkalinephos', 'Calcium', 'Chloride', 'Creatinine', 'Bilirubin_direct',
            'Glucose', 'Lactate', 'Magnesium', 'Phosphate', 'Potassium',
            'Bilirubin_total', 'TroponinI', 'Hct', 'Hgb', 'PTT', 'WBC', 'Fibrinogen',
            'Platelets', 'Age', 'Gender', 'Unit1', 'Unit2', 'HospAdmTime', 'ICULOS']

@app.route('/')
def home():
    return render_template('index.html', features=features)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        input_sequence = []
        for i in range(6):  # 6 time steps
            time_step = []
            for feature in features:
                value = request.form.get(f"{feature}_{i}")
                if value is None or value == "":
                    value = 0  # Fallback default
                time_step.append(float(value))
            input_sequence.append(time_step)

        input_array = np.array(input_sequence).reshape(1, 6, len(features))  # shape: (1, 6, 42)
        prediction = model.predict(input_array)[0][0]
        result = "High Risk of Sepsis" if prediction > 0.5 else "Low Risk of Sepsis"

        return render_template('index.html', features=features, prediction=result)

    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    app.run(debug=True)
