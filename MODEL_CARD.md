# Model card · EnrutaIA (E4)

## Resumen
| | |
|---|---|
| **Modelo** | [Edubel/enrutaia-beto-e4](https://huggingface.co/Edubel/enrutaia-beto-e4), revisión `44de249a4b73af0db16e77329bc589c2ea9fa22d` |
| **Tarea** | Clasificación de texto: 18 dominios de pedidos a un asistente virtual |
| **Modelo base** | `dccuchile/bert-base-spanish-wwm-uncased` (BETO), tokenizador en el commit `d1c9c4565c9d6731e57ed7f027b802697bad861e` |
| **Idioma** | Español (datos en español de España, en minúsculas) |
| **Licencia del código** | MIT |

## Entrenamiento
- **Estrategia:** fine-tuning completo de los 109,864,722 parámetros (experimento E4).
- **Hiperparámetros:** learning rate 3e-5, 4 épocas, batch 32, `max_length = 32`, fp16, semilla 42 fijada antes de crear el modelo. Se conserva la mejor época por macro-F1 de validación.
- **Datos:** splits limpios de Amazon MASSIVE en español (11158 train / 1915 validación / 2806 test), sin fugas entre splits. Ver [`DATA_CARD.md`](DATA_CARD.md).
- **Cómputo:** GPU Tesla T4 gratuita de Google Colab; unos 2.5–4 minutos y 1.99 GB de memoria de GPU.
- **Código:** `src/entrenamiento.py` (`CONFIG_E4`).

## Selección del modelo
Se compararon E4 (fine-tuning completo) y E5-r16 (LoRA) con 3 semillas, usando un **criterio prerregistrado**: E4 solo si su media supera a la de E5-r16 por más de 2 veces la mayor desviación estándar.
E4 = 0.8891 ± 0.0020 y E5-r16 = 0.8830 ± 0.0027 en validación: diferencia 0.0061 > umbral 0.0054, por lo que se eligió E4 (margen estrecho).

## Resultados
| Métrica | Validación | Test (evaluado una sola vez) |
|---|---|---|
| macro-F1 | 0.8897 | **0.8877** |
| Exactitud | 0.8971 | 0.8952 |
| Baseline TF-IDF (E0), macro-F1 | 0.8725 | 0.8654 |

- Dominios más difíciles en test: general (F1 0.674), music (0.783) y recommendation (0.784).
- Confusión principal: general → qa.
- En una muestra de 20 errores de test, solo 2 son fallos claros del modelo; el resto son casos ambiguos, etiquetas dudosas o textos incompletos ([`reports/error_analysis.md`](reports/error_analysis.md)).

## Uso previsto
Clasificar pedidos cortos en español a un asistente virtual en uno de 18 dominios, como componente de enrutamiento. Se sirve con la API de `app/` (`POST /predict`), que devuelve el dominio, su probabilidad y las 3 opciones más probables.

## Usos no previstos y limitaciones
- **No** usar para clasificar PQRS reales de entidades (por ejemplo, colombianas) sin reentrenar y validar con datos de ese contexto: los mensajes reales son más largos, mezclan temas y usan otro vocabulario (cambio de dominio).
- Entrenado con español de España; el desempeño con otras variantes del español no se ha medido.
- Una sola etiqueta por texto: no detecta pedidos con varios temas.
- Las etiquetas de MASSIVE tienen inconsistencias (p. ej. "aleatorio" etiquetado a veces como music y a veces como play); el modelo las hereda.
- Una probabilidad alta no garantiza acierto: hay errores con confianza superior a 0.9.
- La latencia se midió con peticiones secuenciales en CPU (p50 = 91.8 ms); no se midieron cargas simultáneas.

## Consideraciones éticas
Los datos son pedidos de usuarios a un asistente, sin información personal identificable conocida. Si se adaptara a solicitudes ciudadanas, habría que anonimizar los datos, revisar posibles sesgos entre grupos de usuarios y mantener una revisión humana de los casos con baja confianza.

## Cómo citarlo y reproducirlo
Código, datos limpios, resultados y pasos de reproducción en https://github.com/Edubel77/enrutaia (tag `entrega-3`).
