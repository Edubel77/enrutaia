# Data card · EnrutaIA

## 1. Descripción
Textos cortos en español con pedidos de usuarios a un asistente virtual, etiquetados en **18 dominios** (área de atención). Se usan para entrenar y evaluar el clasificador EnrutaIA.

## 2. Origen y licencia
- **Fuente:** Amazon MASSIVE, subconjunto en español (`es-ES`), tomado de la copia `mteb/amazon_massive_intent` (config `es`) en Hugging Face.
- **Etiqueta usada:** el dominio, derivado de la intención original (texto antes del primer `_`, p. ej. `alarm_set` → `alarm`). Las 60 intenciones originales se agrupan en 18 dominios.
- **Licencia:** la copia de `mteb` figura en Hugging Face con licencia Apache-2.0. *Pendiente: verificar la licencia del dataset original MASSIVE en su repositorio oficial.*

## 3. Proceso de limpieza
Implementado en `src/limpieza.py` y cubierto por `tests/test_limpieza.py`. Reglas, en orden:
1. Normalizar para comparar (minúsculas, espacios). El texto guardado **no** se modifica.
2. Eliminar textos con más de un dominio (13 textos con conflicto de etiqueta).
3. Quitar duplicados dentro de cada split (se conserva la primera aparición).
4. Quitar de validación y test los textos presentes en train.
5. Quitar de test los textos presentes en validación.

| Split | Original | Limpio | Eliminados | md5 |
|---|---|---|---|---|
| train | 11514 | 11158 | 356 (3.1 %) | cc0ff7796f8e1d1df56862a9f708d521 |
| validation | 2033 | 1915 | 118 (5.8 %) | ba68845308293612e717aa7c1a55887c |
| test | 2974 | 2806 | 168 (5.6 %) | 4aa30d7940052535f5646e420cf8cd48 |

**Verificación:** `python -m src.verificar_datos` comprueba las huellas md5, la ausencia de fugas y duplicados, y los 18 dominios por split. También se ejecuta como prueba (`tests/test_datos.py`).

## 4. Contenido

| Dominio | train | validation | test |
|---|---|---|---|
| calendar | 1664 | 269 | 394 |
| play | 1354 | 243 | 370 |
| qa | 1176 | 209 | 283 |
| email | 944 | 156 | 268 |
| iot | 676 | 101 | 176 |
| general | 630 | 115 | 180 |
| transport | 561 | 104 | 120 |
| weather | 527 | 113 | 134 |
| lists | 524 | 106 | 135 |
| news | 498 | 81 | 119 |
| recommendation | 423 | 67 | 92 |
| social | 390 | 66 | 106 |
| alarm | 384 | 61 | 91 |
| datetime | 353 | 60 | 85 |
| music | 324 | 53 | 77 |
| audio | 267 | 26 | 49 |
| takeaway | 252 | 43 | 56 |
| cooking | 211 | 42 | 71 |
| **Total** | 11158 | 1915 | 2806 |

- Desbalance en train: 8x entre el dominio más y el menos frecuente; mínimo 211 ejemplos por dominio.
- Textos cortos: mediana de 7 palabras; percentil 99 = 19 palabras.
- Todos los textos están en **minúsculas** (así vienen en MASSIVE).
- 53 % de los tokens son stopwords.

## 5. Tokenización (Semana 3)
- Tokenizador: `dccuchile/bert-base-spanish-wwm-uncased`, commit `d1c9c4565c9d6731e57ed7f027b802697bad861e` (`src/tokenizacion.py`).
- `max_length = 32`, truncamiento y relleno hasta 32. Textos truncados: train 7, validation 0, test 3.
- Detalle en `results/tokenizacion.json`.

## 6. Hallazgos relevantes para el modelado
- **general** es el dominio más difícil: vocabulario genérico y ambiguo; 30 de sus 115 textos de validación se confunden con **qa** (E0).
- El NER de spaCy `es_core_news_sm` no es confiable en este corpus (minúsculas): no se usan entidades.
- Hay textos ambiguos sin contexto ("borrar", "buenas noches") y posibles errores de anotación ("dime mis alarmas" etiquetado como general en train).

## 7. Usos y limitaciones
- **Uso previsto:** entrenar y evaluar clasificadores de dominio para pedidos a un asistente virtual en español.
- **Limitaciones:** son órdenes a un asistente, **no** trámites ni PQRS reales; español de España (`es-ES`); una sola etiqueta por texto; textos muy cortos.
- **Uso no previsto:** clasificar PQRS reales de entidades colombianas sin validar antes con datos de ese contexto.
- **Licencia:** CC BY 4.0 (Creative Commons Attribution 4.0 International), © Amazon.com Inc. o sus afiliadas, según la ficha oficial `AmazonScience/massive` en Hugging Face y el archivo LICENSE incluido con los datos. La copia de `mteb` figura como Apache-2.0, pero se adopta la licencia de la fuente original. El código del repositorio `alexa/massive` usa Apache 2.0, que no aplica a los datos. Uso permitido con atribución; este proyecto cita a Amazon como autor.
