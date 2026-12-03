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
| Ambigüedad real | 7 | "quiero comer algo picante" (takeaway o cooking) |
| Etiqueta dudosa | 5 | "el tiempo estuvo mal hoy" (etiquetado general; parece weather) |
| Falta de contexto | 4 | "¿hay algún concierto próximo de" (texto cortado) |
| Error del modelo | 4 | "lista de adjustes" (menciona "lista" y el modelo predijo qa) |

## Conclusiones
- Solo 4 de los 20 errores (20 %) son fallos claros del modelo; el resto son casos ambiguos, mal etiquetados o incompletos, donde una persona tampoco acertaría con seguridad.
- **general** sigue siendo el dominio más difícil: sus fronteras con qa y calendar son difusas en los propios datos.
- Para mejorar sustancialmente harían falta mejores datos (revisión de etiquetas, guías de anotación más claras), más que un modelo más grande.
- La clasificación de causas es subjetiva: otra persona podría ubicar algunos errores en otra categoría.
