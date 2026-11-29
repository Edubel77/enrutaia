"""Registra en MLflow los experimentos de las Semanas 1 y 2 (E0, E1, E2).

Uso:  python -m src.registrar_mlflow
"""
import json
import subprocess
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, make_pipeline

from src.verificar_datos import MD5_ESPERADO, RUTA_DATOS, verificar

RAIZ = Path(__file__).resolve().parent.parent
mlflow.set_tracking_uri(f"sqlite:///{RAIZ / 'mlflow.db'}")
mlflow.set_experiment("EnrutaIA")


def commit_actual():
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=RAIZ)
    return r.stdout.strip() or "desconocido"


def etiquetas_comunes(origen):
    return {"origen": origen, "commit": commit_actual(),
            "md5_train": MD5_ESPERADO["train"], "md5_validation": MD5_ESPERADO["validation"]}


def registrar_e0():
    """E0 se vuelve a entrenar aquí: el run registra un entrenamiento real."""
    tr = pd.read_csv(RUTA_DATOS / "train.csv")
    va = pd.read_csv(RUTA_DATOS / "validation.csv")
    params = {"palabras_ngram": "1-2", "caracteres_ngram": "2-5", "min_df": 2,
              "sublinear_tf": True, "clasificador": "LogisticRegression", "max_iter": 2000}
    modelo = make_pipeline(
        FeatureUnion([
            ("palabras", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("caracteres", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
        ]),
        LogisticRegression(max_iter=2000),
    )
    with mlflow.start_run(run_name="E0_tfidf"):
        mlflow.set_tags(etiquetas_comunes("entrenado_en_este_run"))
        mlflow.log_params(params)
        modelo.fit(tr["text"], tr["dominio"])
        pred = modelo.predict(va["text"])
        mlflow.log_metrics({"val_macro_f1": f1_score(va["dominio"], pred, average="macro"),
                            "val_accuracy": accuracy_score(va["dominio"], pred)})


def registrar_importado(run_name, ruta_json, params, metricas):
    """E1 y E2: se importan sus resultados guardados (no se reentrenan)."""
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags(etiquetas_comunes("importado"))
        mlflow.log_params(params)
        mlflow.log_metrics(metricas)
        mlflow.log_artifact(str(ruta_json))


if __name__ == "__main__":
    problemas = verificar()
    assert not problemas, f"Datos con problemas, no se registra nada: {problemas}"

    registrar_e0()

    e1 = json.loads((RAIZ / "results/E1_keras.json").read_text())
    registrar_importado("E1_keras", RAIZ / "results/E1_keras.json",
                        {"modelo": "Embedding(64)+GAP+Dropout(0.3)", "semillas": str(e1["semillas"])},
                        {"val_macro_f1": e1["macro_f1_media"], "val_macro_f1_desv": e1["macro_f1_desv"],
                         "val_accuracy": e1["accuracy_media"]})

    e2 = json.loads((RAIZ / "results/E2_zeroshot.json").read_text())
    registrar_importado("E2_zeroshot_largas", RAIZ / "results/E2_zeroshot.json",
                        {"modelo": e2["modelo"], "descripciones": "largas"},
                        {"val_macro_f1": e2["macro_f1"], "val_accuracy": e2["accuracy"]})
    registrar_importado("E2_zeroshot_cortas", RAIZ / "results/E2_zeroshot.json",
                        {"modelo": e2["modelo"], "descripciones": "cortas"},
                        {"val_macro_f1": e2["variante_etiquetas_cortas"]["macro_f1"]})

    runs = mlflow.search_runs(experiment_names=["EnrutaIA"])
    tabla = runs[["tags.mlflow.runName", "tags.origen", "metrics.val_macro_f1", "metrics.val_accuracy"]]
    tabla = tabla.rename(columns=lambda c: c.split(".")[-1]).sort_values("val_macro_f1", ascending=False)
    tabla.to_csv(RAIZ / "results/mlflow_runs.csv", index=False)
    print(tabla.to_string(index=False))
