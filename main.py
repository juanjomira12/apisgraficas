# Ejercicio 3: Predicción de la temperatura de un equipo informático.
# Una empresa de tecnología desea analizar cómo aumenta la temperatura
# de un servidor dependiendo del tiempo que permanece trabajando bajo una carga constante.

import io
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # backend sin ventana (necesario en servidores como Render)
import matplotlib.pyplot as plt
import pandas as pd
from fastapi import FastAPI, Query
from fastapi.responses import RedirectResponse, Response
from pydantic import BaseModel, Field
from sklearn.metrics import r2_score

# ---------------- Datos y modelo ----------------
df = pd.DataFrame({
    "horas": [1, 2, 3, 4, 5, 6, 7, 8],
    "temp":  [25, 28, 31, 35, 38, 42, 45, 49]
})

X = df[["horas"]]
y = df["temp"]

# Modelo ya entrenado, generado con:  python entrenar.py
RUTA_MODELO = Path(__file__).parent / "modelo.pkl"
modelo = joblib.load(RUTA_MODELO)
r2 = r2_score(y, modelo.predict(X))

# ---------------- API ----------------
app = FastAPI(
    title="API Temperatura del Servidor",
    description=(
        "Ejercicio 3: Regresión lineal que predice la temperatura (°C) de un servidor "
        "según las horas que permanece funcionando bajo carga constante."
    ),
    version="1.0.0",
)


class Entrada(BaseModel):
    horas: float = Field(..., gt=0, description="Horas de funcionamiento", examples=[10])


class Prediccion(BaseModel):
    horas: float
    temperatura_predicha: float


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def inicio():
    return RedirectResponse(url="/docs")


@app.get("/datos", tags=["Datos"], summary="Datos de entrenamiento")
def obtener_datos():
    return df.to_dict(orient="records")


@app.get("/modelo", tags=["Modelo"], summary="Pendiente, intercepto y R²")
def info_modelo():
    return {
        "pendiente": round(float(modelo.coef_[0]), 4),
        "intercepto": round(float(modelo.intercept_), 4),
        "r2": round(float(r2), 4),
        "ecuacion": f"temp = {modelo.coef_[0]:.4f} * horas + {modelo.intercept_:.4f}",
    }


@app.get("/predecir", response_model=Prediccion, tags=["Predicción"],
         summary="Predecir temperatura (GET)")
def predecir_get(horas: float = Query(10, gt=0, description="Horas de funcionamiento")):
    temp = modelo.predict(pd.DataFrame({"horas": [horas]}))[0]
    return Prediccion(horas=horas, temperatura_predicha=round(float(temp), 2))


@app.post("/predecir", response_model=Prediccion, tags=["Predicción"],
          summary="Predecir temperatura (POST)")
def predecir_post(entrada: Entrada):
    return predecir_get(entrada.horas)


@app.get("/grafico", tags=["Gráfico"], summary="Dispersión + recta de regresión (PNG)",
         responses={200: {"content": {"image/png": {}}}})
def grafico():
    fig, ax = plt.subplots()
    ax.scatter(X["horas"], y, label="Datos reales")
    ax.plot(X["horas"], modelo.predict(X), color="red", label="Regresión lineal")
    ax.set_xlabel("Horas de funcionamiento")
    ax.set_ylabel("Temperatura (°C)")
    ax.set_title("Tiempo vs temperatura del servidor")
    ax.grid()
    ax.legend()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return Response(content=buf.getvalue(), media_type="image/png")
