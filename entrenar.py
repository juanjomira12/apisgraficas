# Entrena el modelo del Ejercicio 3 y lo guarda en modelo.pkl con joblib.
# Ejecutar:  python entrenar.py

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.DataFrame({
    "horas": [1, 2, 3, 4, 5, 6, 7, 8],
    "temp":  [25, 28, 31, 35, 38, 42, 45, 49]
})

X = df[["horas"]]
y = df["temp"]

modelo = LinearRegression()
modelo.fit(X, y)

print("Pendiente:", modelo.coef_[0])
print("Intercepto:", modelo.intercept_)
print("R²:", r2_score(y, modelo.predict(X)))

joblib.dump(modelo, "modelo.pkl")
print("Modelo guardado en modelo.pkl")
