# Guion de la demo · EnrutaIA (10 minutos)

**Antes de empezar (preparación, fuera del tiempo):**
- Notebook de Colab con la API ya levantada (`uvicorn app.main:app --port 8000`) y el modelo cargado (`/health` → `modelo_cargado: true`). La carga tarda unos 30 s: hacerla **antes**.
- Pestañas abiertas: el repo en GitHub (README), el modelo en Hugging Face y `reports/error_analysis.md`.
- **Plan B sin conexión:** esta misma página con las salidas reales de abajo, ya copiadas.

---

## 1. El problema (1 min)
- Las solicitudes llegan en texto libre y alguien tiene que asignarlas al área correcta: eso retrasa la atención y produce errores.
- **Pregunta:** ¿un modelo preentrenado, adaptado con pocos recursos, clasifica mejor que un método clásico, y a qué costo?
- **Métrica:** macro-F1, porque todas las áreas importan igual, incluidas las pequeñas.

## 2. Los datos (1 min 30 s)
- Amazon MASSIVE en español, agrupado en 18 dominios (desbalance 8x en lugar de 202x con las 60 intenciones).
- **Lo que encontré en el EDA:** 110 textos de validación y 136 de test estaban también en train, y 13 textos tenían dos etiquetas distintas. Limpié los splits para que la evaluación fuera honesta.
- `python -m src.verificar_datos` comprueba con huellas md5 que los datos son siempre los mismos y que no hay fugas.

## 3. Los experimentos (2 min 30 s)
Mostrar la tabla de "Experimentos" del README.
- **E0, TF-IDF:** 0.8725. Un baseline clásico muy fuerte; una red Keras desde cero (E1) solo empató.
- **E2, zero-shot:** 0.44. Sin ejemplos no basta, y es frágil: cambiar las palabras de las etiquetas duplicó el resultado.
- **E4, BETO con fine-tuning:** 0.8891 ± 0.0020 en 3 semillas. **E5, LoRA:** 0.8830 entrenando el 1 % de los parámetros.
- **Dos errores que encontré y corregí:** el pooler de BETO viene sin pesos y congelarlo perjudicaba al modelo; y la semilla se fijaba tarde, así que el mismo experimento daba 0.8856 o 0.8951. Tras corregirlo, da 0.8897 siempre.

## 4. La decisión y el test (1 min 30 s)
- Antes de correr las semillas escribí la regla: **E4 solo si supera a LoRA por más de 2 desviaciones**. E4 la superó por 0.0061 frente a un umbral de 0.0054. Mi preferencia era LoRA, pero **respeté la regla**.
- **El test se usó una sola vez:** E4 = **0.8877**, E0 = 0.8654. La ventaja se confirma (+0.0223) con 2806 textos que ningún modelo había visto.

## 5. Demo en vivo de la API (2 min)
Mostrar `/health`, `/model-info` (revisión exacta del modelo) y luego `POST /predict` con estos textos:

| Tipo | Texto | Salida real (top 3) | Qué decir |
|---|---|---|---|
| Fácil | "pon una alarma para mañana a las seis" | alarm 0.99 · takeaway 0.00 · iot 0.00 | Caso claro: el modelo no duda. |
| Ambiguo | "qué hay en la radio ahora" | play 0.80 · music 0.13 · recommendation 0.04 | La radio puede ser reproducir (play) o información de música (music). El top 3 muestra la duda; por eso la API devuelve más de una opción. |
| Fuera de dominio | "quiero radicar una queja porque la EPS me cobró dos veces la cita" | social 0.98 · general 0.00 · email 0.00 | Una PQRS real. El modelo **tiene que** elegir uno de los 18 dominios (en MASSIVE, "social" incluye quejas a empresas) y lo hace con 98 % de confianza: **una confianza alta no garantiza que el texto pertenezca al dominio**. Es la limitación principal. |
| Entrada inválida | `{"text": "   "}` | HTTP 422 con mensaje claro | La API valida antes de tocar el modelo. |

## 6. Limitaciones y cierre (1 min)
- **Cambio de dominio:** son órdenes a un asistente, no PQRS reales. Para una entidad colombiana habría que reentrenar y validar con sus propios datos, y detectar los textos que no pertenecen a ningún dominio.
- **Análisis de errores:** de 20 errores al azar, solo 2 son fallos claros del modelo; el resto son ambigüedad o etiquetas inconsistentes. Para mejorar más hacen falta mejores datos, no solo un modelo más grande.
- **Cierre:** todo es reproducible desde el repo: datos con md5, 30 pruebas automáticas, experimentos en MLflow y el modelo publicado con su revisión fijada.

---

## Preguntas probables y respuestas cortas
- **¿Por qué macro-F1 y no exactitud?** Porque los dominios están desbalanceados y la exactitud premia acertar los grandes aunque se ignoren los pequeños.
- **¿Por qué E4 y no LoRA, si LoRA es más barato?** Por el criterio prerregistrado. Además, al predecir los dos cuestan casi lo mismo, porque igual hay que cargar BETO; LoRA ahorra en entrenar y guardar versiones.
- **¿Cómo sabes que no hay fugas?** Limpieza con reglas probadas (`tests/test_limpieza.py`) y verificación automática en cada ejecución de pruebas (`tests/test_datos.py`).
- **¿Por qué el test una sola vez?** Si se mira para decidir, deja de medir el desempeño con datos nuevos.
- **¿Qué harías con los textos fuera de dominio?** Por ahora, revisión humana de los casos dudosos; a futuro, entrenar con ejemplos "fuera de dominio" o usar técnicas de detección de anomalías. La confianza sola no sirve, como muestra el ejemplo de la EPS.
- **¿Cuánto tarda en responder?** p50 = 92 ms en CPU, con peticiones secuenciales; no medí carga simultánea.
- **¿Qué hizo la IA y qué hiciste tú?** Está en `AI_USAGE.md`: cada uso, qué acepté o corregí y cómo lo validé, incluidos los errores de la IA que detecté.
