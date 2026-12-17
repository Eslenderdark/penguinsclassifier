import pickle
import pandas as pd
import numpy as np

from pathlib import Path
from flask import Flask, request, jsonify

app = Flask(__name__)

# Ruta de los modelos
models_path = Path(__file__).parent / "models"

# Carga de los modelos
with open(models_path / "logistic_regression.pck", "rb") as f:
    model_lr = pickle.load(f)

with open(models_path / "svm.pck", "rb") as f:
    model_svm = pickle.load(f)

with open(models_path / "decision_tree.pck", "rb") as f:
    model_tree = pickle.load(f)

with open(models_path / "knn.pck", "rb") as f:
    model_knn = pickle.load(f)

# Variables del dataset
categorical = ["island", "sex"]

numerical = [
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g"
]

# Función para realizar predicciones
def predict(data, saved_model):

    dv, scaler, encoder, model = saved_model

    df = pd.DataFrame([data])

    # Codificación de las variables categóricas
    cat = dv.transform(
        df[categorical].to_dict(orient="records")
    )

    # Normalización de las variables numéricas
    num = scaler.transform(df[numerical])

    # Unión de las variables
    X = np.concatenate([cat, num], axis=1)

    # Predicción y recuperación del nombre de la especie
    prediction = model.predict(X)
    species = encoder.inverse_transform(prediction)[0]

    return str(species)


# Servicio de regresión logística
@app.route("/predict/logistic", methods=["POST"])
def predict_logistic():
    data = request.get_json()
    species = predict(data, model_lr)

    return jsonify({
        "model": "Logistic Regression",
        "species": species
    })


# Servicio SVM
@app.route("/predict/svm", methods=["POST"])
def predict_svm():
    data = request.get_json()
    species = predict(data, model_svm)

    return jsonify({
        "model": "SVM",
        "species": species
    })


# Servicio de árbol de decisión
@app.route("/predict/tree", methods=["POST"])
def predict_tree():
    data = request.get_json()
    species = predict(data, model_tree)

    return jsonify({
        "model": "Decision Tree",
        "species": species
    })


# Servicio KNN
@app.route("/predict/knn", methods=["POST"])
def predict_knn():
    data = request.get_json()
    species = predict(data, model_knn)

    return jsonify({
        "model": "KNN",
        "species": species
    })


# Inicio del servidor Flask
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000)