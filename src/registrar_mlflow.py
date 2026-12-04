"""Registra en MLflow TODOS los experimentos de EnrutaIA (E0 a E5 y la evaluación final en test).

E0 se reentrena aquí (es determinista y tarda segundos); los demás se importan de sus JSON en results/.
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
RESULTADOS = RAIZ / "results"
mlflow.set_tracking_uri(f"sqlite:///{RAIZ / 'mlflow.db'}")
mlflow.set_experiment("EnrutaIA")


def commit_actual():
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=RAIZ)
    return r.stdout.strip() or "desconocido"


def etiquetas(origen, semana):
    return {"origen": origen, "semana": semana, "commit": commit_actual(),
            "md5_train": MD5_ESPERADO["train"], "md5_validation": MD5_ESPERADO["validation"]}


def leer(nombre):
    return json.loads((RESULTADOS / f"{nombre}.json").read_text())


def registrar(run_name, tags, params, metricas, artefacto=None):
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags(tags)
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metricas.items() if v is not None})
        if artefacto:
            mlflow.log_artifact(str(artefacto))


def registrar_e0():
    """E0 se reentrena: el run registra un entrenamiento real."""
    tr = pd.read_csv(RUTA_DATOS / "train.csv")
    va = pd.read_csv(RUTA_DATOS / "validation.csv")
    modelo = make_pipeline(
        FeatureUnion([
            ("palabras", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("caracteres", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
        ]),
        LogisticRegression(max_iter=2000),
    ).fit(tr["text"], tr["dominio"])
    pred = modelo.predict(va["text"])
    registrar("E0_tfidf", etiquetas("entrenado_en_este_run", 1),
              {"modelo": "TF-IDF palabras 1-2 + caracteres 2-5 + LogisticRegression"},
              {"val_macro_f1": f1_score(va["dominio"], pred, average="macro"),
               "val_accuracy": accuracy_score(va["dominio"], pred),
               "test_macro_f1": leer("evaluacion_test")["E0"]["test_macro_f1"]})


def registrar_transformer(nombre, semana, params_extra=None):
    """E3, E3b, E4 y E5: se importan de su JSON (entrenados en Colab con GPU)."""
    r = leer(nombre)
    params = {k: r.get(k) for k in ["modelo_base", "learning_rate", "epocas", "semilla", "max_length",
                                     "lora_r", "congelar_encoder", "entrenar_pooler"] if k in r}
    params.update(params_extra or {})
    registrar(r["experimento"], etiquetas("importado", semana), params,
              {"val_macro_f1": r["val_macro_f1"], "val_accuracy": r.get("val_accuracy"),
               "parametros_entrenables": r.get("parametros_entrenables"),
               "minutos_entrenamiento": r.get("minutos_entrenamiento"),
               "memoria_gpu_max_gb": r.get("memoria_gpu_max_gb"),
               "tamano_guardado_mb": r.get("tamano_guardado_mb")},
              RESULTADOS / f"{nombre}.json")


if __name__ == "__main__":
    problemas = verificar()
    assert not problemas, f"Datos con problemas, no se registra nada: {problemas}"

    # Semanas 1 y 2
    registrar_e0()
    e1 = leer("E1_keras")
    registrar("E1_keras", etiquetas("importado", 1), {"modelo": "Embedding(64)+GAP+Dropout(0.3)",
                                                      "semillas": e1["semillas"]},
              {"val_macro_f1": e1["macro_f1_media"], "val_macro_f1_desv": e1["macro_f1_desv"],
               "val_accuracy": e1["accuracy_media"]}, RESULTADOS / "E1_keras.json")
    e2 = leer("E2_zeroshot")
    registrar("E2_zeroshot_cortas", etiquetas("importado", 2), {"modelo": e2["modelo"], "descripciones": "cortas"},
              {"val_macro_f1": e2["variante_etiquetas_cortas"]["macro_f1"]}, RESULTADOS / "E2_zeroshot.json")

    # Semana 3
    for nombre in ["E3_beto_congelado", "E3b_beto_congelado_pooler", "E5_lora_r8",
                   "E4_s42", "E4_s123", "E4_s2024",
                   "comprobacion_modulo_e5r16_s42", "E5_r16_s123", "E5_r16_s2024"]:
        registrar_transformer(nombre, 3)

    # Evaluación final (única evaluación en test)
    ev, final = leer("evaluacion_test"), leer("modelo_final")
    tags = etiquetas("evaluacion_final", 3) | {"md5_test": ev["md5_test"],
                                               "repo_hf": final["repo_id"], "revision_hf": final["revision"]}
    registrar("E4_final_test", tags, {"modelo": "E4 semilla 42 (elegido por criterio prerregistrado)"},
              {"val_macro_f1": ev["E4_final"]["val_macro_f1"], "test_macro_f1": ev["E4_final"]["test_macro_f1"],
               "test_accuracy": ev["E4_final"]["test_accuracy"]}, RESULTADOS / "evaluacion_test.json")

    runs = mlflow.search_runs(experiment_names=["EnrutaIA"])
    columnas = ["tags.mlflow.runName", "tags.semana", "tags.origen", "metrics.val_macro_f1", "metrics.test_macro_f1"]
    tabla = runs[[c for c in columnas if c in runs.columns]].rename(columns=lambda c: c.split(".")[-1])
    tabla = tabla.sort_values(["semana", "runName"]).reset_index(drop=True)
    tabla.to_csv(RESULTADOS / "mlflow_runs.csv", index=False)
    print(tabla.to_string(index=False))
