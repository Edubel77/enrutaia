# EnrutaIA

Clasificador de solicitudes en español que asigna cada texto a un área de atención.

## Dataset
- **Fuente:** Amazon MASSIVE, subconjunto en español (`mteb/amazon_massive_intent`, config `es`).
- **Tamaño:** 11.500 train / 2.030 validación / 2.970 test (splits oficiales).
- **Objetivo:** Clasificar en 18 dominios (área de atención); las 60 intenciones quedan como extensión opcional.
- **Por qué:** datos limpios, etiquetados y en español; permite enfocar el tiempo en el modelo.
- **Limitación:** son órdenes a un asistente virtual, no trámites ni PQRS reales.
  
## Problema
Las solicitudes de usuarios llegan en texto libre y alguien debe asignarlas al área correcta, lo que retrasa la atención y produce errores de enrutamiento.
**Pregunta del proyecto:** ¿un modelo adaptado con pocos recursos de cómputo clasifica estas solicitudes en 18 dominios mejor que un baseline clásico, y a qué costo?
**Métrica principal:** macro-F1 en validación (todas las áreas pesan igual). El test se evalúa una sola vez, al final de la Semana 3.
## Hallazgos del EDA (Día 3)

- Splits estratificados: la proporción de cada dominio es similar en train, validación y test.
- Textos cortos: mediana de 7 palabras; el 99 % tiene 19 palabras o menos.
- Fugas detectadas: 344 duplicados dentro de train; 110 textos de validación y 136 de test también aparecen en train.
- Conflictos de etiqueta: 13 textos aparecen con más de un dominio (ambigüedad o error de anotación).
- Decisión: splits limpios (opción 2). Se eliminan los textos con conflicto, los duplicados dentro de cada split y los textos de validación/test presentes en train (y de test presentes en validación). Se documentará en DATA_CARD.md cuántos ejemplos se quitaron.

## Datos limpios (Día 4)
Generados con `src/limpieza.py` (reglas del EDA, cubiertas por `tests/test_limpieza.py`).

| Split | Original | Limpio | Eliminados | Mín. por dominio | md5 |
|---|---|---|---|---|---|
| train | 11514 | 11158 | 356 (3.1 %) | 211 | cc0ff7796f8e1d1df56862a9f708d521 |
| validation | 2033 | 1915 | 118 (5.8 %) | 26 | ba68845308293612e717aa7c1a55887c |
| test | 2974 | 2806 | 168 (5.6 %) | 49 | 4aa30d7940052535f5646e420cf8cd48 |

Verificación sobre los datos reales: 0 textos compartidos entre train, validación y test; 18 dominios en cada split.
Archivos: `data/limpio/train.csv`, `data/limpio/validation.csv`, `data/limpio/test.csv`.

## Baseline (E0)
TF-IDF (palabras 1-2 + caracteres 2-5) + regresión logística, entrenado en train limpio y evaluado en validación:
**macro-F1 = 0.873 · exactitud = 0.879** (`results/E0_tfidf.json`). Es la referencia que deben superar los demás modelos.
- Dominio más difícil: general (F1 0.605).
- "qa" funciona como cajón de sastre (precisión 0.702, recall 0.923).


## Experimentos (Semana 1)
| ID | Modelo | macro-F1 validación | Semillas | Archivo |
|---|---|---|---|---|
| E0 | TF-IDF (palabras + caracteres) + regresión logística | 0.8725 | determinista | `results/E0_tfidf.json` |
| E1 | Keras: Embedding(64) + promedio + softmax | 0.8732 ± 0.0019 | 42, 123, 2024 | `results/E1_keras.json` |

**Conclusión:** empate técnico (E0 cae dentro de la variación de E1). Ante el empate, la referencia es E0 por ser más simple, determinista y liviano. Los modelos preentrenados (Semanas 2-3) deberán superarlo con claridad.
## Preprocesamiento lingüístico (Día 6)
- Modelo: spaCy `es_core_news_sm` (instalar con `python -m spacy download es_core_news_sm`).
- Los textos de MASSIVE vienen en minúsculas: el NER del modelo pequeño no es confiable (detecta verbos como entidades, p. ej. "pon" como ORG). **Decisión: no se usan entidades como características.**
- 53 % de los tokens son stopwords.

| Variante de E0 | macro-F1 validación | Diferencia |
|---|---|---|
| Texto original | 0.8725 | — |
| Lemas | 0.8764 | +0.0039 |
| Lemas sin stopwords | 0.8451 | −0.0274 |

Quitar stopwords empeora: palabras como "qué", "mi" o "me" son pistas del dominio.
**Decisión:** se mantiene E0 original como referencia. La mejora de E0-lemas (+0.0039) es pequeña y no compensa agregar spaCy como dependencia ni hacer más lento el procesamiento, cuando el modelo base ya funciona bien. Además, los Transformers de la Semana 3 trabajan con texto crudo..

## Representaciones de texto (Día 7)
| Representación | macro-F1 validación |
|---|---|
| BoW (palabras) | 0.8559 |
| TF-IDF (palabras) | 0.8570 |
| TF-IDF (palabras 1-2) | 0.8499 |
| **E0:** TF-IDF palabras 1-2 + caracteres 2-5 | **0.8725** |
| E0-lemas (spaCy) | 0.8764 |
| E1: Embedding aprendido | 0.8732 ± 0.0019 |

- Los fragmentos de caracteres aportan la mayor mejora (+0.0226 sobre TF-IDF palabras 1-2).
- Los embeddings de E1 agrupan palabras **del mismo dominio**, no sinónimos (p. ej. "luz" cerca de "café" y "aspirar", todos de iot).
- Tokenizador de BETO (WordPiece): 0.03 % de tokens [UNK] en validación, frente a 4.7 % de palabras desconocidas en E1.
- **Decisión:** `max_length = 32` para la Semana 3 (percentil 99 = 20 tokens + [CLS] y [SEP], con margen).

   ## Diagnóstico de E0 (Día 8)
- La confusión más frecuente es **general → qa: 30 de 115** textos de general (26 %). La segunda es music → play (9).
- qa funciona como "cajón de sastre": recibe textos de general (30), news (8) y play (7).
- `class_weight="balanced"` **no mejora**: macro-F1 0.8699 frente a 0.8725, y general baja de 0.6047 a 0.5950 (`results/E0_class_weight.json`).
- **Conclusión:** el problema de general no es el desbalance (115 ejemplos en validación), sino la ambigüedad con qa. **Decisión:** E0 se mantiene sin `class_weight`.


## Zero-shot: E2 (Día 9)
Modelo NLI `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, plantilla "Esta solicitud trata sobre {}.", sin usar ejemplos de entrenamiento.

| Variante | macro-F1 validación | F1 general | F1 qa |
|---|---|---|---|
| Descripciones largas | 0.2187 | 0.000 | 0.089 |
| Etiquetas cortas | 0.4357 | 0.099 | 0.037 |
| E0 (referencia) | **0.8725** | 0.605 | 0.798 |

- El diagnóstico descartó un fallo técnico: el ejemplo de la ficha técnica del modelo da "politics" con 0.966.
- El zero-shot es **frágil**: cambiar solo las palabras de las etiquetas duplica el macro-F1 (+0.217), y el sesgo cambia de clase (de transport a recommendation y social).
- Sin ejemplos, no aprende la frontera entre general y qa. **Conclusión:** la Semana 3 hará fine-tuning de un modelo preentrenado.
- 
## Comparación de baselines (Entrega 2)
| ID | Modelo | ¿Usa ejemplos de EnrutaIA? | macro-F1 validación |
|---|---|---|---|
| E0 | TF-IDF palabras 1-2 + caracteres 2-5 + regresión logística | Sí | **0.8725** (determinista) |
| E1 | Keras: Embedding(64) + promedio + softmax | Sí | 0.8732 ± 0.0019 (3 semillas) |
| E2 | Zero-shot NLI (mDeBERTa), etiquetas cortas | No | 0.4357 |
E0 y E1 empatan técnicamente; E2 muestra que sin ejemplos no basta. Todos los runs están registrados en MLflow (`results/mlflow_runs.csv`). La documentación de los datos está en `DATA_CARD.md`.

## Cómo reproducir
1. `pip install -r requirements.txt` y `python -m spacy download es_core_news_sm`.
2. Verificar los datos: `python -m src.verificar_datos` (huellas md5, fugas, duplicados y dominios).
3. Ejecutar las pruebas: `python -m pytest tests/ -v` (19 pruebas; las 3 de tokenización necesitan conexión a Hugging Face).
4. Registrar E0, E1 y E2 en MLflow: `python -m src.registrar_mlflow` (E0 se reentrena y debe dar macro-F1 = 0.8725).
5. Los notebooks de cada día están en `notebooks/`.

## Fine-tuning de BETO (Día 11)
Modelo base `dccuchile/bert-base-spanish-wwm-uncased`, `max_length = 32`, semilla 42 (una ejecución; 3 semillas el Día 13).

| ID | Estrategia | Parámetros entrenables | macro-F1 validación | Minutos (T4) | GPU |
|---|---|---|---|---|---|
| E0 | TF-IDF + regresión logística (referencia) | — | 0.8725 | < 1 (CPU) | — |
| E3 | BETO congelado, solo clasificador | 13,842 (0.01 %) | 0.7175 | ~1.5 | 0.51 GB |
| E3b | BETO congelado, pooler + clasificador | 604,434 (0.55 %) | 0.7828 | ~1.5 | 0.51 GB |
| **E4** | **Fine-tuning completo** (lr 3e-5, 4 épocas) | 109,864,722 (100 %) | **0.8897** | ~4 | 1.99 GB |

- E4 supera a E0 por +0.0172 en esta ejecución (pendiente de confirmar con 3 semillas).
- **general → qa** baja de 30 a 15 casos y el F1 de general sube de 0.605 a 0.670; qa → general sube de 9 a 11: la frontera entre ambos dominios es ambigua en los propios datos.
- **Reproducibilidad:** la semilla debe fijarse **antes** de crear el modelo (la cabeza de clasificación y el pooler se inicializan al azar). Tras la corrección, dos ejecuciones de E4 dan 0.8897 y 0.8897.
- El pooler de BETO no viene en el checkpoint (MISSING): congelarlo junto con el encoder perjudica a E3.
### LoRA: E5 (Día 12)
BETO congelado + adaptadores LoRA en `query` y `value` (lr 5e-4, 5 épocas), con **pooler y clasificador entrenables** (el pooler viene MISSING en el checkpoint).

| ID | Estrategia | Entrenables | macro-F1 | Min | GPU | Guardado |
|---|---|---|---|---|---|---|
| E4 | Fine-tuning completo | 109,864,722 (100 %) | 0.8897 | 3.7 | 1.99 GB | 439 MB (calculado) |
| E5 | LoRA r=8 | 899,346 (0.81 %) | 0.8807 | 2.0 | 0.99 GB | 3.6 MB |
| E5 | LoRA r=16 | 1,194,258 (1.08 %) | 0.8854 | 1.9 | 1.0 GB | 4.8 MB |

- LoRA queda cerca de E4 y por encima de E0, con la mitad de tiempo y memoria y ~91 veces menos disco. Con una sola semilla, las diferencias entre E4, r=8 y r=16 están dentro de la variación por inicialización: se confirmará con 3 semillas.
- **Nota para reproducir en Colab:** desinstalar `torchao` (`pip uninstall -y torchao`) antes de usar PEFT; la versión preinstalada es incompatible.
## Evaluación final (Día 13)
**Criterio prerregistrado** (fijado antes de correr las semillas): E4 se elige solo si media(E4) − media(E5-r16) > 2 × máx(desviación).

| Modelo | macro-F1 validación (semillas 42, 123, 2024) | vs E0 |
|---|---|---|
| E4 · fine-tuning completo | 0.8891 ± 0.0020 | +0.0166 |
| E5-r16 · LoRA | 0.8830 ± 0.0027 | +0.0105 |
| E0 · TF-IDF | 0.8725 (determinista) | — |

Diferencia E4 − E5-r16 = 0.0061 > umbral 0.0054 → **modelo final: E4** (margen estrecho; se respeta el criterio).

**Única evaluación en test** (2806 textos, `results/evaluacion_test.json`):

| Modelo | macro-F1 validación | **macro-F1 test** |
|---|---|---|
| **E4 (final, semilla 42)** | 0.8897 | **0.8877** |
| E0 | 0.8725 | 0.8654 |

La ventaja de E4 sobre E0 se confirma en test (+0.0223). Análisis de errores en `reports/error_analysis.md`: solo 2 de 20 errores de una muestra son fallos claros del modelo.

**Modelo publicado:** [Edubel/enrutaia-beto-e4](https://huggingface.co/Edubel/enrutaia-beto-e4) · revisión fijada en `results/modelo_final.json`.
## API (Día 14)
Servicio FastAPI que carga el modelo final **una vez** al arrancar, desde Hugging Face y con la revisión fijada en `results/modelo_final.json`.

| Endpoint | Método | Descripción |
|---|---|---|
| `/health` | GET | Estado del servicio y si el modelo está cargado |
| `/model-info` | GET | Modelo, revisión exacta, métricas y dominios |
| `/predict` | POST | `{"text": "..."}` → dominio, probabilidad y top 3 |

**Ejecutar en local:**
```bash
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```
Documentación interactiva en `http://localhost:8000/docs`.

**Ejemplo:**
```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"text": "enciende las luces de la sala"}'
# {"dominio":"iot","probabilidad":0.9949,"top3":[...],"revision_modelo":"44de249a…"}
```

**Errores:** 422 si el texto está vacío, solo tiene espacios, supera 500 caracteres o falta el campo `text`; 503 si el modelo no está disponible (la API sigue viva).

**Pruebas:** `tests/test_api.py` (11 pruebas con un clasificador falso, sin descargar el modelo).

**Latencia** (200 peticiones secuenciales, CPU de Colab, `results/latencia_api.json`): p50 = 91.8 ms · p95 = 243.9 ms · máx = 450.4 ms. No se midieron peticiones simultáneas.
