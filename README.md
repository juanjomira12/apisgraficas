# API Temperatura del Servidor (Ejercicio 3)

Regresión lineal (scikit-learn) servida con FastAPI. Predice la temperatura de un servidor según las horas de funcionamiento.

## Endpoints
| Método | Ruta | Descripción |
|---|---|---|
| GET | `/docs` | Swagger UI (la raíz `/` redirige aquí) |
| GET | `/datos` | Datos de entrenamiento |
| GET | `/modelo` | Pendiente, intercepto, R² y ecuación |
| GET | `/predecir?horas=10` | Predicción |
| POST | `/predecir` | Predicción con body `{"horas": 10}` |
| GET | `/grafico` | Gráfico de dispersión + recta (PNG) |

## Ejecutar en local
```
pip install -r requirements.txt
uvicorn main:app --reload
```
Abrir http://127.0.0.1:8000/docs

## Desplegar en Render
1. Subir esta carpeta a un repositorio de GitHub.
2. En Render: **New → Web Service** → conectar el repositorio.
3. Configuración:
   - Runtime: Python
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - Instance: Free
4. Deploy. Swagger queda en `https://<tu-servicio>.onrender.com/docs`.

(Alternativa: **New → Blueprint** usando el `render.yaml` incluido.)
