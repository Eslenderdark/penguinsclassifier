import pandas as pd
import numpy as np
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_extraction import DictVectorizer

# Carga del dataset
df = sns.load_dataset("penguins")

print("Dataset original:")
print(df.head())
print("Número de registros:", len(df))

# Eliminación de valores nulos
df = df.dropna().reset_index(drop=True)

print("\nDataset limpio:")
print("Número de registros:", len(df))
print(df.isnull().sum())

# Separación de las variables
X = df.drop(columns=["species"])
y = df["species"]

# Codificación de la variable objetivo
encoder = LabelEncoder()
y = encoder.fit_transform(y)

print("\nEspecies codificadas:")
for i, species in enumerate(encoder.classes_):
    print(i, "=", species)

# División de los datos
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDatos de entrenamiento:", len(X_train))
print("Datos de prueba:", len(X_test))

# Variables categóricas
categorical = ["island", "sex"]

# Variables numéricas
numerical = [
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g"
]

# Conversión de las variables categóricas a diccionarios
train_dict = X_train[categorical].to_dict(orient="records")
test_dict = X_test[categorical].to_dict(orient="records")

# Codificación one-hot
dv = DictVectorizer(sparse=False)

X_train_cat = dv.fit_transform(train_dict)
X_test_cat = dv.transform(test_dict)

print("\nVariables categóricas codificadas:")
print(dv.get_feature_names_out())

# Normalización de las variables numéricas
scaler = StandardScaler()

X_train_num = scaler.fit_transform(X_train[numerical])
X_test_num = scaler.transform(X_test[numerical])

# Unión de variables categóricas y numéricas
X_train = np.concatenate(
    [X_train_cat, X_train_num],
    axis=1
)

X_test = np.concatenate(
    [X_test_cat, X_test_num],
    axis=1
)

print("\nMedia de las variables normalizadas:")
print(np.round(X_train_num.mean(axis=0), 4))

print("\nDesviación típica:")
print(np.round(X_train_num.std(axis=0), 4))

print("\nDimensiones finales:")
print("Entrenamiento:", X_train.shape)
print("Prueba:", X_test.shape)

# Regresión logística
from sklearn.linear_model import LogisticRegression

model_lr = LogisticRegression(max_iter=1000)
model_lr.fit(X_train, y_train)

accuracy_lr = model_lr.score(X_test, y_test)

print("\nRegresión logística:")
print("Precisión:", round(accuracy_lr * 100, 2), "%")

# Máquinas de soporte vectorial
from sklearn.svm import SVC

model_svm = SVC(kernel="rbf", C=1.0, gamma="scale")
model_svm.fit(X_train, y_train)

accuracy_svm = model_svm.score(X_test, y_test)

print("\nSVM:")
print("Precisión:", round(accuracy_svm * 100, 2), "%")


# Árbol de decisión
from sklearn.tree import DecisionTreeClassifier

model_tree = DecisionTreeClassifier(random_state=42)
model_tree.fit(X_train, y_train)

accuracy_tree = model_tree.score(X_test, y_test)

print("\nÁrbol de decisión:")
print("Precisión:", round(accuracy_tree * 100, 2), "%")


# K vecinos más próximos
from sklearn.neighbors import KNeighborsClassifier

model_knn = KNeighborsClassifier(n_neighbors=5)
model_knn.fit(X_train, y_train)

accuracy_knn = model_knn.score(X_test, y_test)

print("\nKNN:")
print("Precisión:", round(accuracy_knn * 100, 2), "%")


# Serialización de los modelos
import pickle

with open("models/logistic_regression.pck", "wb") as f:
    pickle.dump((dv, scaler, encoder, model_lr), f)

with open("models/svm.pck", "wb") as f:
    pickle.dump((dv, scaler, encoder, model_svm), f)

with open("models/decision_tree.pck", "wb") as f:
    pickle.dump((dv, scaler, encoder, model_tree), f)

with open("models/knn.pck", "wb") as f:
    pickle.dump((dv, scaler, encoder, model_knn), f)

print("\nLos cuatro modelos se han guardado correctamente.")