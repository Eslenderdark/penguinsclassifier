import requests
import json
import sys

url = "http://127.0.0.1:8000/predict"

# Datos del primer pingüino
penguin1 = {
    "island": "Torgersen",
    "bill_length_mm": 39.5,
    "bill_depth_mm": 18.5,
    "flipper_length_mm": 190,
    "body_mass_g": 3800,
    "sex": "Male"
}

# Datos del segundo pingüino
penguin2 = {
    "island": "Biscoe",
    "bill_length_mm": 47.8,
    "bill_depth_mm": 14.5,
    "flipper_length_mm": 215,
    "body_mass_g": 4800,
    "sex": "Female"
}

# Modelos disponibles
models = {
    "logistic": "Regresión logística",
    "svm": "SVM",
    "tree": "Árbol de decisión",
    "knn": "KNN"
}

# Función para enviar las peticiones
def send_requests(endpoint):

    print("\nMODELO:", models[endpoint])

    for i, penguin in enumerate([penguin1, penguin2], start=1):

        print("\nPetición", i)
        print("Datos enviados:")
        print(json.dumps(penguin, indent=4))

        response = requests.post(
            f"{url}/{endpoint}",
            json=penguin,
            timeout=10
        )

        print("Código HTTP:", response.status_code)
        print("Respuesta:")
        print(response.text)


# Ejecución del cliente
if len(sys.argv) > 1:
    send_requests(sys.argv[1])
else:
    for endpoint in models:
        send_requests(endpoint)