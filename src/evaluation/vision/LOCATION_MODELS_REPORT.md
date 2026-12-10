# Modelos locales con localización FDI

Se probaron seis checkpoints de numeración FDI y el modelo20 que predice pieza y patología conjuntamente. Pesos originales sin cambios; CPU secuencial. No existe un checkpoint de cuatro clases llamado cuadrante en los 20 best auditados. Los FDI32 codifican la pieza; el primer dígito indica el cuadrante. El conjunto de97 clases incluye etiquetas como21_caries. Esta salida sí permite obtener el cuadrante del modelo, sin dividir geométricamente la imagen.

## Prueba de numeración

20 imágenes fijadas por SHA256(file_name) del training público quadrant_enumeration. Referencias completas por pieza, mapeadas por nombres reales de categories_1/categories_2 (no asumir que el ID numérico equivale al nombre). No comparar AP32 con AP4 de patología como si fueran la misma tarea. Datos potencialmente vistos en entrenamiento; selección solo provisional.

| Modelo | mAP50 | mAP50:95 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|
| 02_modelo1_fdi_panoramicas-2 | 0.8473 | 0.3574 | 489 | 102 | 72 |
| 03_detector_fdi_panoramicas-4 | 0.7959 | 0.3427 | 458 | 183 | 103 |
| 12_modelo1_fdi-2 | 0.4669 | 0.2567 | 79 | 17 | 482 |
| 13_modelo1_fdi-3 | 0.4669 | 0.2567 | 79 | 17 | 482 |
| 17_modelo1_fdi_small | 0.5063 | 0.2728 | 72 | 9 | 489 |
| 19_modelo1_fdi | 0.3119 | 0.1741 | 38 | 36 | 523 |

El02 obtuvo el mayor AP95 observado de numeración sobre esta muestra, no superioridad independiente. Disponible como recorrido solo FDI, sin detección de caries.

## Modelo20: pieza y patología conjuntas

Mismas50 imágenes/262 referencias de diagnóstico del protocolo previo. Para comparar patología se redujo la etiqueta FDI_patología a cuatro patologías, sin cambiar cajas o scores. mAP50=0.772375; mAP50:95=0.604405; TP=188, FP=49, FN=74, F1=0.753507. Input1024, frente a640 del05; se comparan pipelines, no arquitecturas aisladas. No se convierte este score reducido en AP97 o calidad de pieza+patología.

Localización condicionada a matching correcto de patología/IoU≥0,50 a confidence≥0,25: cuadrante correcto en 186/188; pieza correcta en 186/188. No es accuracy global: excluye detecciones sin matching y objetos omitidos. Los errores se conservan en joint_location_conditional_metrics.json. La correspondencia se fijó por score/IoU, sin seleccionar por acierto FDI.

## Integración

Opción principal: modelo20, una única inferencia con etiquetas conjuntas reales. Alternativas independientes: modelo02 solo numeración FDI y modelo05 solo patología. No se fusionan pesos, datasets ni salidas de modelos distintos. Se retiraron las guías geométricas de la interfaz. Se preserva la etiqueta original (model_class_name), score, pieza y cuadrante; no se recalcula el score al decodificar FDI.

Colores: verde≥80%, amarillo70–<80%, rojo<65%, gris65–<70%. Colores de score, no gravedad. Las cajas proceden del modelo y permanecen en memoria; no se escriben imágenes ni se transmiten a servicios. Las pruebas públicas son funcionales y no tienen ground truth de validation.

Archivos: evaluate_location.py, vision_location_worker.py, vision_location_adapter.py, location_predictions/, location_model_comparison.json/csv, joint_model_evaluation.json y pruebas dirigidas. La carga segura reutiliza weights_only=True y verificaciónSHA256 del worker original, que no se ha modificado. No se repiten ni alteran los experimentos RAG o anteriores de patología.
