"""Carga el modelo final de EnrutaIA (versión fijada) y predice dominios."""
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.tokenizacion import MAX_LENGTH

RAIZ = Path(__file__).resolve().parent.parent
INFO_MODELO = json.loads((RAIZ / "results" / "modelo_final.json").read_text())


class Clasificador:
    """Se crea UNA vez al iniciar la API; luego cada petición solo llama a predecir()."""

    def __init__(self, repo_id: str = INFO_MODELO["repo_id"], revision: str = INFO_MODELO["revision"]):
        self.revision = revision
        self.tokenizador = AutoTokenizer.from_pretrained(repo_id, revision=revision)
        self.modelo = AutoModelForSequenceClassification.from_pretrained(repo_id, revision=revision).eval()
        self.dominios = [self.modelo.config.id2label[i] for i in range(self.modelo.config.num_labels)]

    @torch.no_grad()
    def predecir(self, texto: str) -> dict:
        entrada = self.tokenizador(texto, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        probs = torch.softmax(self.modelo(**entrada).logits[0], dim=-1)
        top = torch.topk(probs, k=3)
        top3 = [{"dominio": self.dominios[i], "probabilidad": round(float(p), 4)}
                for p, i in zip(top.values, top.indices)]
        return {"dominio": top3[0]["dominio"], "probabilidad": top3[0]["probabilidad"],
                "top3": top3, "revision_modelo": self.revision}
