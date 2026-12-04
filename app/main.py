"""API de EnrutaIA: clasifica solicitudes en español en 18 dominios."""
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from app.esquemas import InfoModelo, Prediccion, Solicitud

logger = logging.getLogger("enrutaia")
RAIZ = Path(__file__).resolve().parent.parent
INFO_MODELO = json.loads((RAIZ / "results" / "modelo_final.json").read_text())


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Se ejecuta UNA vez al arrancar: carga el modelo. Si falla, la API sigue viva y responde 503."""
    app.state.clasificador = None
    if os.getenv("ENRUTAIA_CARGAR_MODELO", "1") == "1":
        try:
            from app.modelo import Clasificador          # import aquí: torch solo se carga si hace falta
            app.state.clasificador = Clasificador()
            logger.info("Modelo cargado: %s @ %s", INFO_MODELO["repo_id"], INFO_MODELO["revision"][:7])
        except Exception:
            logger.exception("No se pudo cargar el modelo")
    yield


app = FastAPI(title="EnrutaIA", version="1.0.0", lifespan=lifespan,
              description="Clasifica solicitudes cortas en español en 18 dominios (BETO con fine-tuning).")


def obtener_clasificador(request: Request):
    clasificador = getattr(request.app.state, "clasificador", None)
    if clasificador is None:
        raise HTTPException(status_code=503, detail="El modelo no está disponible. Intente más tarde.")
    return clasificador


@app.get("/health")
def health(request: Request):
    """¿Está vivo el servicio? ¿Está cargado el modelo?"""
    return {"estado": "ok", "modelo_cargado": getattr(request.app.state, "clasificador", None) is not None}


@app.get("/model-info", response_model=InfoModelo)
def model_info(request: Request):
    """Qué modelo responde, en qué versión exacta y con qué resultados."""
    clasificador = obtener_clasificador(request)
    return {**INFO_MODELO, "dominios": clasificador.dominios}


@app.post("/predict", response_model=Prediccion)
def predict(solicitud: Solicitud, request: Request):
    """Clasifica un texto y devuelve el dominio, su probabilidad y las 3 opciones más probables."""
    return obtener_clasificador(request).predecir(solicitud.text)
