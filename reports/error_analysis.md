# Análisis de errores · E4 (modelo final) en test

**Modelo:** BETO uncased con fine-tuning completo (E4, semilla 42). **Test:** 2806 textos, evaluado una sola vez.
**Resultado:** macro-F1 = 0.8877 (E0: 0.8654). Detalle en `results/evaluacion_test.json`.

## Dominios más difíciles (F1 en test)
| Dominio | F1 |
|---|---|
| general | 0.674 |
| music | 0.783 |
| recommendation | 0.784 |

## Confusiones más frecuentes
general → qa (18), play → music (13), general → calendar (13), qa → general (9), news → qa (9).

## Clasificación de una muestra de 20 errores
Muestra al azar con semilla fija (`reports/errores_test_muestra.csv`), clasificada manualmente.

| Causa | Cantidad | Ejemplo |
|---|---|---|
| Ambigüedad real | 8 | "quiero comer algo picante" (takeaway o cooking) |
| Etiqueta dudosa | 6 | "pon mi playlist en modo aleatorio" (real play; casi idéntica a una frase de train etiquetada music) |
| Falta de contexto | 4 | "¿hay algún concierto próximo de" (texto cortado) |
| Error del modelo | 2 | "lista de adjustes" (menciona "lista" y el modelo predijo qa) |

## Conclusiones
- Solo 2 de los 20 errores (10 %) son fallos claros del modelo; el resto son casos ambiguos, mal etiquetados o incompletos, donde una persona tampoco acertaría con seguridad.
- **general** sigue siendo el dominio más difícil: sus fronteras con qa y calendar son difusas en los propios datos.
- Errores con confianza alta revelan inconsistencias de etiquetado: en train, "aleatorio" aparece en music (15) y en play (11) con frases casi idénticas (p. ej. "pon la playlist en modo aleatorio" → music). El error #14 ("pon mi playlist en modo aleatorio", real play, predicho music con 0.93) repite una frase de train etiquetada como music.
- Para mejorar sustancialmente harían falta mejores datos (revisión de etiquetas, guías de anotación más claras), más que un modelo más grande.
- La clasificación de causas es subjetiva: otra persona podría ubicar algunos errores en otra categoría.
