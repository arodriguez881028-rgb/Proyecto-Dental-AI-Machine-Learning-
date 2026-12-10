# Dental AI Vision — auditoría y evaluación local

6 de diciembre de 2026. Pesos y datasets originales conservados. Inferencia CPU local secuencial; sin entrenamiento nuevo, test independiente ni acceso al holdout RAG.

## Evidencia y procedencia

Inventario: 68 archivos .pt, 41 hashes distintos y 20 entrenamientos. Clases verificadas mediante carga restringida `weights_only=True`, SHA-256 y allowlist tras inspección estática de pickle. Grupos: 12 patología4, 6 FDI32, 1 morfología4, 1 FDI/patología97. Los cinco Keras generales no son candidatos dentales. No se comparan métricas entre tareas diferentes.

Datos públicos oficiales DENTEX: https://zenodo.org/records/7812323 y https://dentex.grand-challenge.org/data/ (CC BY 4.0). `training_data.zip`: 705 panorámicas de diagnóstico, 3.529 anotaciones; 705 decodificadas, cero corruptas y sin duplicados exactos de archivo/píxel dentro de ese grupo. Distribución: Impacted604, Caries2189, Periapical158, Deep578. Validation descargada: 51 archivos, 50 únicos, un grupo duplicado, sin etiquetas. Solapamiento exacto por hash de archivo train/validation: 0. No se verificaron duplicados aproximados ni separación por paciente.

Las rutas originales Linux y sus particiones no se recuperaron. Estos datos públicos de entrenamiento pudieron usarse para crear los checkpoints. Descargar de nuevo no demuestra independencia. Las métricas siguientes son exploratorias; las métricas de validación independiente siguen NA en `vision_metrics.json`. No hay validación clínica.

## Diseño de la comparación

Se fijaron 50 imágenes válidas ordenadas por SHA256(file_name), tras exclusión de duplicados/ambigüedades, antes de inferir. No se estratificó ni ajustó tras observar resultados. Referencias: 262 cajas, cuatro clases presentes (46/173/14/29). Manifiesto con IDs, hashes y anotación original en `exploratory_dataset_manifest.json`.

Los 12 entrenamientos de patología se evaluaron sobre las mismas imágenes: 11 configuraciones de pesos/input únicas, 550 inferencias. Modelos05/06 tienen el mismo hash y comparten predicciones y medición, sin contarlos como réplicas independientes. Se mantuvo input original 224 o640 según checkpoint; se comparan pipelines de cada modelo, no arquitectura aislada. Modelos14/15 producen las mismas predicciones en esta muestra, sin demostrar igualdad de parámetros.

Letterbox rect=True, RGB float32/255, sin augmentation. AP: confidence mínima0,001, NMS IoU0,70, matching por clase a IoU0,50..0,95 cada0,05, interpolación por envolvente en101 puntos. Punto operativo fijo: confidence≥0,25 y matchingIoU≥0,50. AP no es el score jerárquico oficial completo de DENTEX. El código y tres fixtures sintéticos de matching/AP acompañan los resultados. No se cambiaron umbrales tras observar métricas.

## Resultados comunes

| Modelo | mAP50 | mAP50:95 | TP | FP | FN | F1 |
|---|---:|---:|---:|---:|---:|---:|
| 01_modelo2_patologia | 0.0000 | 0.0000 | 0 | 126 | 262 | 0.0000 |
| 04_dental_gpu_v5 | 0.8910 | 0.6920 | 220 | 60 | 42 | 0.8118 |
| 05_proyecto_final_modelo | 0.9135 | 0.7672 | 228 | 34 | 34 | 0.8702 |
| 06_dental_gpu_v5_final-2 | 0.9135 | 0.7672 | 228 | 34 | 34 | 0.8702 |
| 07_dental_gpu_v6_yolov8m | 0.6994 | 0.5150 | 158 | 44 | 104 | 0.6810 |
| 08_dental_gpu_v4_final | 0.7830 | 0.5996 | 208 | 63 | 54 | 0.7805 |
| 09_dental_gpu_v5_final | 0.8677 | 0.6759 | 217 | 48 | 45 | 0.8235 |
| 10_dental_gpu_v3_enriquecid | 0.1388 | 0.0884 | 81 | 124 | 181 | 0.3469 |
| 11_dental_cpu_v1 | 0.1285 | 0.0888 | 99 | 167 | 163 | 0.3750 |
| 14_dental_gpu_v1-2 | 0.1224 | 0.0779 | 133 | 358 | 129 | 0.3533 |
| 15_dental_gpu_v1 | 0.1224 | 0.0779 | 133 | 358 | 129 | 0.3533 |
| 16_dental_gpu_v1-3 | 0.1317 | 0.0885 | 135 | 299 | 127 | 0.3879 |

## Selección provisional actual

Mayor mAP50:95 observado en las 50 panorámicas y 262 cajas de referencia comunes: 0.7672. Empata con 06 porque sus pesos son idénticos. F1=0.8702 a confidence 0.25 e IoU 0.50. Viable en CPU y memoria medida <1 GiB de worker. Selección solo provisional: datos públicos de entrenamiento potencialmente vistos, sin validación independiente ni superioridad clínica demostrada.

**05_proyecto_final_modelo · YOLOv8s**, 11,137,148 parámetros, 85.35MiB de checkpoint, input640. Arquitectura verificada por YAML/grafo guardado (C2f, depth0,33,width0,5), no inferida del nombre. Cambio desde Nano documentado en selection_decision.json; selección anterior preservada en checkpoints.

Precision=228/(228+34)=0.870229; recall=228/262=0.870229; F1=456/(456+34+34)=0.870229. IoU medio condicionado a los 228 TP=0.919475; no representa todas las cajas.

| Clase | GT | TP | FP | FN | Precision | Recall | F1 | AP50:95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Impacted | 46 | 45 | 2 | 1 | 0.9574 | 0.9783 | 0.9677 | 0.8610 |
| Caries | 173 | 145 | 24 | 28 | 0.8580 | 0.8382 | 0.8480 | 0.7399 |
| Periapical_Lesion | 14 | 11 | 1 | 3 | 0.9167 | 0.7857 | 0.8462 | 0.6928 |
| Deep_Caries | 29 | 27 | 7 | 2 | 0.7941 | 0.9310 | 0.8571 | 0.7751 |

## Errores y límites de las métricas

Los 34 FN se concentran en Caries28, Periapical3, Deep2, Impacted1. La clase Periapical solo tiene14 referencias: no hacer afirmaciones firmes con ese soporte. No se adjudicaron errores clínicos por inspección humana. Cajas exactas, errores por imagen, PR y matriz diagnóstica se derivan de las referencias reales; no se envían radiografías a servicios ni se incrustan aquí.

La matriz es diagnóstica: matching score-ordenado sin condición de clase, para mostrar confusiones; sus emparejamientos pueden diferir del matching por clase usado para AP. Fondo/fondo es NA, no un TN. No existen unidades negativas por paciente definidas: Accuracy, Specificity, MCC, Brier y ROC-AUC son NA. Dice no aplica a un detector sin máscaras. No se fabrican intervalos clínicos; cajas de una misma imagen y pacientes desconocidos impiden tratarlas como muestras independientes.

El Nano obtuvo cero matches con estas panorámicas completas/input224. Esto sugiere incompatibilidad de escala/unidad de anotación con el uso anterior; no demuestra inutilidad en recortes. Se conservan sus resultados y controles técnicos, incluidas detecciones fuera de dominio en el control geométrico. No interpretar confidence como probabilidad clínica.

## Recursos y reproducibilidad

Modelo05 CPU: mediana0.069489s, media0.088959s, p950.090790s, N=50. Primer caso incluye inicialización; importaciones/arranque y carga no se incluyen en estas latencias. Pico RSS del worker542.64MiB, excluye Ollama/Streamlit y resto del equipo. No es una prueba de concurrencia ni de memoria total. MPS no benchmarkeado.

`build_inventory.py` y `build_artifacts.py` regeneran metadatos/figuras desde registros y cachés. El notebook Vision ejecutado verifica y muestra los resultados sin repetir inferencia. `evaluate_exploratory.py` vuelve a auditar el ZIP y usa cachés por hashes; si faltan, ejecuta workers CPU secuencialmente. Mantener el ZIP original en Downloads; no se extrajeron ni modificaron imágenes.

Registros históricos: `models_comparison.csv` conserva checkpoint y última época por separado. Sus datasets/N originales no son verificables, por lo que no se presentan como comparables a esta muestra. El mAP histórico inusualmente cercano a mAP50:95 del Nano requiere su evaluador original para validarlo.

El frontend acepta PNG/JPEG≤10MiB,≤16MP,≥32×32. Uploads y anotaciones solo en memoria; carga perezosa de un modelo en worker con red bloqueada y sin autodescargas. La prueba sobre panorámica pública sin etiquetas es funcional, distinta de esta evaluación anotada. No hay diagnóstico ni recomendación clínica.
