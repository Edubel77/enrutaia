"""Entrenamiento reproducible de EnrutaIA (Semana 3): datos, modelo completo o LoRA, y Trainer."""
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments, set_seed)

from src.tokenizacion import MAX_LENGTH, MODELO_BASE, tokenizar

RAIZ = Path(__file__).resolve().parent.parent
DOMINIOS = json.loads((RAIZ / "results" / "etiquetas.json").read_text())["dominios"]
ID2LABEL = dict(enumerate(DOMINIOS))
LABEL2ID = {d: i for i, d in ID2LABEL.items()}
COMMIT_TOKENIZADOR = json.loads((RAIZ / "results" / "tokenizacion.json").read_text())["commit_tokenizador"]

# Configuraciones de los experimentos (Días 11 y 12)
CONFIG_E4 = {"lr": 3e-5, "epocas": 4, "lora_r": None, "modulos_extra": None}
CONFIG_E5_R16 = {"lr": 5e-4, "epocas": 5, "lora_r": 16, "modulos_extra": ["pooler"]}


def cargar_tokenizador():
    """El tokenizador en la versión exacta registrada el Día 10."""
    return AutoTokenizer.from_pretrained(MODELO_BASE, revision=COMMIT_TOKENIZADOR)


def preparar_split(split, tok):
    """Lee data/limpio/<split>.csv y lo tokeniza. Las etiquetas usan el orden de results/etiquetas.json."""
    d = pd.read_csv(RAIZ / "data" / "limpio" / f"{split}.csv")
    ds = Dataset.from_pandas(
        pd.DataFrame({"text": d["text"], "labels": d["dominio"].map(LABEL2ID)}), preserve_index=False)
    return ds.map(lambda lote: tokenizar(lote["text"], tok), batched=True)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    pred = np.argmax(logits, axis=-1)
    return {"macro_f1": f1_score(labels, pred, average="macro"), "accuracy": accuracy_score(labels, pred)}


def crear_modelo(semilla, lora_r=None, modulos_extra=None):
    """Sin lora_r: modelo completo (E4). Con lora_r: BETO congelado + adaptadores LoRA (E5).
    La semilla se fija ANTES de crear el modelo (lección del Día 11)."""
    set_seed(semilla)
    modelo = AutoModelForSequenceClassification.from_pretrained(
        MODELO_BASE, num_labels=len(DOMINIOS), id2label=ID2LABEL, label2id=LABEL2ID)
    if lora_r is not None:
        from peft import LoraConfig, TaskType, get_peft_model
        config = LoraConfig(task_type=TaskType.SEQ_CLS, r=lora_r, lora_alpha=2 * lora_r,
                            lora_dropout=0.1, target_modules=["query", "value"],
                            modules_to_save=list(modulos_extra) if modulos_extra else None)
        modelo = get_peft_model(modelo, config)
    return modelo


def entrenar(nombre, train_ds, val_ds, tok, lr, epocas, semilla=42, batch=32,
             lora_r=None, modulos_extra=None, carpeta_modelo=None):
    """Entrena, evalúa en validación y guarda results/<nombre>.json. Devuelve (trainer, resultado)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    modelo = crear_modelo(semilla, lora_r, modulos_extra)
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    total = sum(p.numel() for p in modelo.parameters())
    print(f"{nombre}: parámetros entrenables {entrenables:,} de {total:,} ({entrenables / total:.2%})")

    args = TrainingArguments(
        output_dir=f"/content/checkpoints/{nombre}",
        num_train_epochs=epocas, learning_rate=lr,
        per_device_train_batch_size=batch, per_device_eval_batch_size=64,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="macro_f1",
        fp16=torch.cuda.is_available(), seed=semilla, report_to="none", logging_strategy="epoch",
    )
    trainer = Trainer(model=modelo, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      processing_class=tok, compute_metrics=compute_metrics)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    inicio = time.time()
    trainer.train()
    minutos = (time.time() - inicio) / 60
    metricas = trainer.evaluate()

    if carpeta_modelo:                                   # guardar el modelo (o el adaptador LoRA)
        trainer.model.save_pretrained(carpeta_modelo)
        tok.save_pretrained(carpeta_modelo)

    resultado = {"experimento": nombre, "modelo_base": MODELO_BASE, "commit_tokenizador": COMMIT_TOKENIZADOR,
                 "lora_r": lora_r, "modulos_extra": modulos_extra, "learning_rate": lr, "epocas": epocas,
                 "semilla": semilla, "batch": batch, "max_length": MAX_LENGTH,
                 "parametros_entrenables": entrenables, "parametros_totales": total,
                 "val_macro_f1": round(metricas["eval_macro_f1"], 4),
                 "val_accuracy": round(metricas["eval_accuracy"], 4),
                 "minutos_entrenamiento": round(minutos, 1),
                 "memoria_gpu_max_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
                 if torch.cuda.is_available() else None}
    (RAIZ / "results" / f"{nombre}.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False))
    return trainer, resultado
