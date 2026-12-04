"""Pruebas de la API de EnrutaIA con un clasificador falso (rápidas, sin descargar el modelo)."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

REVISION_REAL = json.loads((Path(__file__).resolve().parent.parent / "results" / "modelo_final.json")
                           .read_text())["revision"]


class ClasificadorFalso:
    """Imita al Clasificador real: misma interfaz, respuestas fijas."""
    dominios = ["alarm", "general", "qa"]
    revision = "revision-falsa"

    def __init__(self):
        self.ultimo_texto = None

    def predecir(self, texto):
        self.ultimo_texto = texto
        return {"dominio": "alarm", "probabilidad": 0.9,
                "top3": [{"dominio": "alarm", "probabilidad": 0.9},
                         {"dominio": "general", "probabilidad": 0.06},
                         {"dominio": "qa", "probabilidad": 0.04}],
                "revision_modelo": self.revision}


@pytest.fixture
def falso():
    return ClasificadorFalso()


@pytest.fixture
def cliente(monkeypatch, falso):
    monkeypatch.setenv("ENRUTAIA_CARGAR_MODELO", "0")          # no descargar el modelo real
    with TestClient(app) as c:
        app.state.clasificador = falso
        yield c


@pytest.fixture
def cliente_sin_modelo(monkeypatch):
    monkeypatch.setenv("ENRUTAIA_CARGAR_MODELO", "0")
    with TestClient(app) as c:
        yield c                                               # el clasificador queda en None


def test_health_con_modelo(cliente):
    r = cliente.get("/health")
    assert r.status_code == 200
    assert r.json() == {"estado": "ok", "modelo_cargado": True}


def test_predict_caso_feliz(cliente):
    r = cliente.post("/predict", json={"text": "pon una alarma"})
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["dominio"] == "alarm"
    assert len(cuerpo["top3"]) == 3
    assert set(cuerpo) == {"dominio", "probabilidad", "top3", "revision_modelo"}


def test_predict_quita_espacios_antes_de_clasificar(cliente, falso):
    cliente.post("/predict", json={"text": "   pon una alarma   "})
    assert falso.ultimo_texto == "pon una alarma"


@pytest.mark.parametrize("cuerpo", [
    {"text": ""},                    # vacío
    {"text": "    "},                # solo espacios
    {"text": "x" * 501},             # demasiado largo
    {"texto": "hola"},               # campo mal escrito
    {},                              # sin cuerpo útil
])
def test_predict_entradas_invalidas_dan_422(cliente, cuerpo):
    assert cliente.post("/predict", json=cuerpo).status_code == 422


def test_predict_sin_modelo_da_503(cliente_sin_modelo):
    r = cliente_sin_modelo.post("/predict", json={"text": "pon una alarma"})
    assert r.status_code == 503


def test_health_sin_modelo_sigue_vivo(cliente_sin_modelo):
    r = cliente_sin_modelo.get("/health")
    assert r.status_code == 200
    assert r.json()["modelo_cargado"] is False


def test_model_info_usa_la_revision_registrada(cliente):
    cuerpo = cliente.get("/model-info").json()
    assert cuerpo["revision"] == REVISION_REAL
    assert cuerpo["dominios"] == ["alarm", "general", "qa"]
