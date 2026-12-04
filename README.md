# EnrutaIA

Clasificador de solicitudes en español que asigna cada texto a una de **18 áreas de atención** (dominios), construido como proyecto integrador del programa *IA Nivel Intermedio: Entrenamiento y Adaptación de Modelos*.

**Resultado principal:** un BETO con fine-tuning completo (E4) obtiene **macro-F1 = 0.8877 en test**, frente a **0.8654** del baseline clásico TF-IDF (E0), entrenando 4 minutos en una GPU gratuita. El modelo está publicado en Hugging Face y se sirve con una API en FastAPI.

## Contenido
1. [Problema](#problema)
2. [Datos](#datos)
3. [Experimentos](#experimentos)
4. [Evaluación final](#evaluación-final)
5. [Análisis de errores](#análisis-de-errores)
6. [API](#api)
7. [Cómo reproducir](#cómo-reproducir)
8. [Limitaciones](#limitaciones)
9. [Estructura del repositorio](#estructura-del-repositorio)
10. [Uso de IA en el desarrollo](#uso-de-ia-en-el-desarrollo)

## Problema
Las solicitudes de usuarios llegan en texto libre y alguien debe asignarlas al área correcta, lo que retrasa la atención y produce errores de enrutamiento.

- **Pregunta del proyecto:** ¿un modelo preentrenado, adaptado con pocos recursos de cómputo, clasifica estas solicitudes en 18 dominios mejor que un baseline clásico, y a qué costo?
- **Métrica principal:** macro-F1 (todas las áreas pesan igual). Las decisiones se toman en validación; el test se evaluó **una sola vez**, al final.
- **Respuesta:** sí. E4 supera a E0 en validación (3 semillas) y en test (+0.0223).

## Datos
- **Fuente:** Amazon MASSIVE, subconjunto en español (`mteb/amazon_massive_intent`, config `es`). Ficha completa en [`DATA_CARD.md`](DATA_CARD.md).
- **Objetivo:** 18 dominios (la parte de la intención antes del primer `_`, p. ej. `alarm_set` → `alarm`), con desbalance 8x (frente a 202x de las 60 intenciones).
- **Hallazgos del EDA:** textos cortos (mediana de 7 palabras; percentil 99 = 19); todos en minúsculas; 344 duplicados dentro de train; 110 textos de validación y 136 de test también presentes en train; 13 textos con más de un dominio.
- **Limpieza** (`src/limpieza.py`, cubierta por pruebas): se eliminan los textos con conflicto de etiqueta, los duplicados internos y los textos de validación/test presentes en train (y de test presentes en validación).

| Split | Original | Limpio | Eliminados | Mín. por dominio | md5 |
|---|---|---|---|---|---|
| train | 11514 | 11158 | 356 (3.1 %) | 211 | cc0ff7796f8e1d1df56862a9f708d521 |
| validation | 2033 | 1915 | 118 (5.8 %) | 26 | ba68845308293612e717aa7c1a55887c |
| test | 2974 | 2806 | 168 (5.6 %) | 49 | 4aa30d7940052535f5646e420cf8cd48 |

`python -m src.verificar_datos` comprueba las huellas md5, la ausencia de fugas y duplicados, y los 18 dominios por split.

## Experimentos
Todos los experimentos están registrados en MLflow; `python -m src.registrar_mlflow` regenera la tabla completa (`results/mlflow_runs.csv`).

### Semanas 1 y 2: baselines
| ID | Modelo | ¿Usa ejemplos? | macro-F1 validación |
|---|---|---|---|
| **E0** | TF-IDF palabras 1-2 + caracteres 2-5 + regresión logística | Sí | **0.8725** (determinista) |
| E1 | Keras: Embedding(64) + promedio + softmax | Sí | 0.8732 ± 0.0019 (3 semillas) |
| E2 | Zero-shot NLI (mDeBERTa), etiquetas cortas | No | 0.4357 |

- E0 y E1 **empatan técnicamente**; ante el empate se toma E0 como referencia por ser más simple y determinista.
- **Preprocesamiento con spaCy** (`es_core_news_sm`): lematizar da +0.0039 y quitar stopwords da −0.0274 ("qué", "mi" o "me" son pistas del dominio). Se mantiene el texto original. El NER del modelo pequeño no es confiable en este corpus (minúsculas), así que no se usan entidades.
- **Representaciones:** los fragmentos de caracteres son lo que más aporta a E0 (+0.0226). El tokenizador de BETO deja 0.03 % de tokens [UNK], frente a 4.7 % de palabras desconocidas en E1.
- **Diagnóstico de E0:** la confusión principal es general → qa (30 de 115). `class_weight="balanced"` no mejora (0.8699): el problema de general es la ambigüedad, no el desbalance.
- **Zero-shot (E2):** bajo y frágil; cambiar solo las palabras de las etiquetas duplica el macro-F1 (0.2187 → 0.4357). Sin ejemplos, no aprende las fronteras entre dominios.

### Semana 3: adaptación de BETO
Modelo base `dccuchile/bert-base-spanish-wwm-uncased`, `max_length = 32`, código en `src/entrenamiento.py`.

| ID | Estrategia | Entrenables | macro-F1 validación | Min (T4) | GPU | Guardado |
|---|---|---|---|---|---|---|
| E3 | BETO congelado, solo clasificador | 13,842 (0.01 %) | 0.7175 | 1.6 | 0.51 GB | — |
| E3b | BETO congelado, pooler + clasificador | 604,434 (0.55 %) | 0.7828 | 1.6 | 0.51 GB | — |
| **E4** | **Fine-tuning completo** (lr 3e-5, 4 épocas) | 109,864,722 (100 %) | **0.8891 ± 0.0020** | ~2.5–4 | 1.99 GB | 439 MB (calculado) |
| E5 | LoRA r=8 (query, value) + pooler | 899,346 (0.81 %) | 0.8807 | 2.0 | 0.99 GB | 3.6 MB |
| E5 | LoRA r=16 (query, value) + pooler | 1,194,258 (1.08 %) | 0.8830 ± 0.0027 | 1.9 | 1.0 GB | 4.8 MB |

E4 y E5-r16 con 3 semillas (42, 123, 2024); el resto con semilla 42.

**Lecciones técnicas:**
- El **pooler** de BETO no viene en el checkpoint (MISSING en el LOAD REPORT): congelarlo perjudica a E3, y en LoRA hay que entrenarlo explícitamente (`modules_to_save=["pooler"]`).
- **Reproducibilidad:** la semilla debe fijarse **antes** de crear el modelo; si no, la cabeza aleatoria depende del estado de la sesión (E4 con la misma semilla dio 0.8856 y 0.8951). Tras la corrección, las ejecuciones repetidas dan exactamente 0.8897.
- **LoRA** ahorra ≈2x en tiempo y memoria de entrenamiento y ≈91x en disco, pero al predecir hay que cargar BETO completo, así que no ahorra en inferencia.

## Evaluación final
**Criterio prerregistrado** (fijado antes de correr las semillas): E4 se elige solo si media(E4) − media(E5-r16) > 2 × máx(desviación).
Diferencia = 0.0061 > umbral = 0.0054 → **modelo final: E4** (margen estrecho; se respeta el criterio). Detalle en `results/decision_modelo_final.json`.

**Única evaluación en test** (2806 textos, `results/evaluacion_test.json`):

| Modelo | macro-F1 validación | **macro-F1 test** | Exactitud test |
|---|---|---|---|
| **E4 (final, semilla 42)** | 0.8897 | **0.8877** | 0.8952 |
| E0 | 0.8725 | 0.8654 | 0.8699 |

La ventaja de E4 sobre E0 se confirma en test (+0.0223). La validación fue una buena guía: E4 pasa de 0.8897 a 0.8877.

**Modelo publicado:** [Edubel/enrutaia-beto-e4](https://huggingface.co/Edubel/enrutaia-beto-e4), revisión `44de249a4b73af0db16e77329bc589c2ea9fa22d` (fijada en `results/modelo_final.json`). Ficha técnica en [`MODEL_CARD.md`](MODEL_CARD.md).

## Análisis de errores
Detalle en [`reports/error_analysis.md`](reports/error_analysis.md).
- Dominios más difíciles en test: general (F1 0.674), music (0.783) y recommendation (0.784).
- Confusiones principales: general → qa (18), play → music (13) y general → calendar (13).
- En una muestra al azar de 20 errores, **solo 2 son fallos claros del modelo**; el resto son ambigüedad real (8), etiquetas dudosas (6) o falta de contexto (4).
- Los errores con confianza alta revelan **etiquetas inconsistentes**: frases casi idénticas con "aleatorio" aparecen en train como music y como play.

## API
Servicio FastAPI (`app/`) que carga el modelo final **una vez** al arrancar, desde Hugging Face y con la revisión fijada.

| Endpoint | Método | Descripción |
|---|---|---|
| `/health` | GET | Estado del servicio y si el modelo está cargado |
| `/model-info` | GET | Modelo, revisión exacta, métricas y dominios |
| `/predict` | POST | `{"text": "..."}` → dominio, probabilidad y top 3 |

```bash
uvicorn app.main:app --port 8000          # documentación interactiva en http://localhost:8000/docs
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"text": "enciende las luces de la sala"}'
# {"dominio":"iot","probabilidad":0.9949,"top3":[...],"revision_modelo":"44de249a…"}
```

- **Errores:** 422 si el texto está vacío, solo tiene espacios, supera 500 caracteres o falta el campo `text`; 503 si el modelo no está disponible (la API sigue viva).
- **Latencia** (200 peticiones secuenciales, CPU de Colab, `results/latencia_api.json`): p50 = 91.8 ms · p95 = 243.9 ms. No se midieron peticiones simultáneas.

## Cómo reproducir
1. `pip install -r requirements.txt` y `python -m spacy download es_core_news_sm`.
   En Colab, antes de usar PEFT: `pip uninstall -y torchao` (la versión preinstalada es incompatible).
2. Verificar los datos: `python -m src.verificar_datos`.
3. Pruebas: `python -m pytest tests/ -v` → **30 pruebas** (datos, limpieza, preprocesamiento, tokenización y API). Las de spaCy y tokenización se omiten con un aviso si falta el modelo de spaCy o la conexión a Hugging Face; las de la API usan un clasificador falso y no descargan el modelo.
4. Registrar todos los experimentos en MLflow: `python -m src.registrar_mlflow` (E0 se reentrena y debe dar macro-F1 = 0.8725).
5. Reentrenar los modelos de la Semana 3 (GPU): `notebooks/D13_evaluacion.ipynb`, que usa `src/entrenamiento.py`. Con la semilla 42, E4 debe dar 0.8897 en validación.
6. Levantar la API: `uvicorn app.main:app --port 8000`.

Los notebooks de cada día están en `notebooks/`.

## Limitaciones
- **Cambio de dominio:** los datos son órdenes cortas a un asistente virtual en español de España, no trámites ni PQRS reales. En una entidad colombiana, los mensajes son más largos, mezclan varios temas y usan vocabulario institucional; el modelo **no debe usarse allí sin reentrenarlo y validarlo con datos de ese contexto**.
- Una etiqueta por texto; textos en minúsculas.
- La frontera entre general y qa (y entre play y music) es ambigua en los propios datos: hay un techo que ningún modelo puede superar sin mejores etiquetas.
- La elección final entre E4 y E5-r16 se basó en 3 semillas y un margen estrecho.
- La latencia se midió con peticiones secuenciales en una CPU compartida.

## Estructura del repositorio
```
app/            API FastAPI (esquemas, carga del modelo, endpoints)
data/limpio/    splits limpios (verificados por md5)
notebooks/      un notebook por día de la formación
reports/        análisis de errores
results/        métricas de todos los experimentos (JSON) y tabla de MLflow
src/            limpieza, verificación, tokenización, entrenamiento y registro en MLflow
tests/          30 pruebas automáticas
DATA_CARD.md · MODEL_CARD.md · AI_USAGE.md · requirements.txt
```

## Uso de IA en el desarrollo
El código se escribió con ayuda de asistentes de IA, revisado y validado en cada caso. [`AI_USAGE.md`](AI_USAGE.md) registra cada uso: qué se pidió, qué se aceptó o corrigió y cómo se validó, incluidos los errores de la IA que se detectaron y corrigieron (p. ej. el pooler congelado y la semilla fijada después de crear el modelo).

## Licencia
Código bajo licencia MIT (`LICENSE`).
