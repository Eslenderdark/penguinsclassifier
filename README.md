# Penguins Classifier

Tasca 3 - Programació d'intel·ligència artificial - Adrián Iglesias Montero

Proyecto de clasificación de pingüinos del archipiélago de Palmer mediante cuatro modelos de aprendizaje automático.

## Modelos utilizados

- Regresión logística
- SVM
- Árbol de decisión
- KNN

## Configuración del entorno

```cmd

conda env create -f environment.yml

conda activate penguins

```

## Entrenamiento de los modelos

```cmd

python train.py

```

## Ejecución del servidor

```cmd

python server.py

```

## Ejecución del cliente

Desde una segunda terminal con el entorno activado:

```cmd

python client.py

```
## Dataset

Dataset Palmer Penguins, obtenido mediante Seaborn.