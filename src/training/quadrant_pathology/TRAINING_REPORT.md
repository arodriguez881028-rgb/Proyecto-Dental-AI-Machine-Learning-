# Ajuste local de patología y cuadrante directo

## Resultado y procedencia

Modelo nuevo: quad16_yolov8s_finetuned, 16 clases Q1–Q4 × cuatro patologías. Predice cuadrante y patología directamente en una caja, sin FDI ni guías geométricas. Inicio desde ~/TODOS_LOS_MODELOS/01_MODELOS_ENTRENADOS/06_dental_gpu_v5_final-2/last.pt, fuente de mejor mAP de patología entre los checkpoints locales evaluados. Los pesos originales se conservaron; pesos nuevos en ./training/quadrant_pathology/runs/quad16_mps_full_01/weights/best.pt.

Entrenamiento realizado: 23 épocas; checkpoint elegido: época15 por mAP@50:95 de validación. Duración completa del proceso de ajuste/finalval: 20.2min. Límite configurado30épocas y early stopping8. DispositivoMPS, batch1,640máximo lado, backbone10capas congelado, AdamW, acumulación nominal8. Cabeza16inicializada reutilizando características de patología y copiando canales originales a las cuatro alternativas de cuadrante; no entrenamiento desde cero.

## Datos y referencias

705panorámicas de diagnóstico DENTEX:564para ajuste,141para validación.3529cajas en total:2825train y704val. División fija por SHA256 de nombre con semilla textual quad16-split-v1; hashes de archivo disjuntos. Sin identificadores de pacientes ni comprobación de duplicados aproximados. No puede demostrarse independencia porque el modelo base pudo entrenarse con estas imágenes. Diez imágenes de esta validación también participaron en la selección previa del modelo base. Los resultados NO son validación clínica externa. No se abrió test ni holdout del RAG.

Las etiquetas usan categories_1 (cuadrante) y categories_3 (patología), leídas por sus nombres; no se usa category_id_2 de numeración dental. Las imágenes derivadas se redimensionaron localmente a lado máximo640, preservando aspecto. Originales en ZIP intactos. Se desactivaron flips, rotaciones, mosaic, traslación, escala aleatoria y otras augmentations para conservar el significado de cuadrante. No se enviaron imágenes o etiquetas a servicios.

## Evaluación del checkpoint elegido

Inferencia del recorrido operativo con confidence mínima0,001 para AP, NMSIoU0,70. AP101puntos aIoU0,50..0,95 cada0,05. Precision/recall/F1/TP/FP/FN a confidence≥0,25 y matchingIoU≥0,50. Sin augmentation. Métricas derivadas de predicciones guardadas sobre originales de141imágenes. Las métricas del validador durante entrenamiento pueden diferir por su forma de ejecutar NMS y acumulación, y se conservan separadas.

| Tarea / modelo | mAP50 | mAP50:95 | Precision | Recall | F1 | TP/FP/FN |
|---|---:|---:|---:|---:|---:|---|
| Nuevo: cuadrante y patología16 | 0.7962 | 0.6249 | 0.8036 | 0.7614 | 0.7819 | 536/131/168 |
| Nuevo: patología4reducida | 0.8126 | 0.6374 | 0.8156 | 0.7727 | 0.7936 | 544/123/160 |
| Base06: patología4 | 0.9450 | 0.8049 | 0.9378 | 0.8991 | 0.9181 | 633/42/71 |

Cuadrante correcto entre detecciones emparejadas por patología/IoU: 528/544. Es una fracción condicionada: no incluye cajas sin matching ni patologías omitidas. No presentarla como Accuracy global. Los dos modelos de patología4 comparten imágenes/referencias; la tarea conjunta16es más exigente y no se compara como idéntica a cuatro patologías.

## Caries por cuadrante

| Cuadrante | Referencias caries/profunda | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 145 | 115 | 29 | 30 | 0.7986 | 0.7931 | 0.7958 |
| Q2 | 120 | 91 | 29 | 29 | 0.7583 | 0.7583 | 0.7583 |
| Q3 | 135 | 90 | 26 | 45 | 0.7759 | 0.6667 | 0.7171 |
| Q4 | 137 | 101 | 18 | 36 | 0.8487 | 0.7372 | 0.7891 |

El soporte de algunos grupos no relacionados con caries es muy pequeño (p.ej.Q2Periapical:2en validación), por lo que APmacro16puede fluctuar. Los scores no son probabilidades clínicas calibradas. Colores verdes≥80%, amarillos70–<80%, rojos<65%, grises65–<70% reflejan score, no gravedad.

## Identificación del modelo original del enlace

El repositorio https://github.com/arodriguez881028-rgb/dental-caries-detection-yolo11 declara YOLO11nNano, weights/best_yolo11n_dental.pt. El blob publicado coincide con la copia local y con01_modelo2_patologia (SHA256 29c0a3c84fb78f2a6a28a4a8755366c6e1a241ebd0289ccdf0c97ad3f227cb2a). Sus clases son cuatro patologías, no cuatro cuadrantes. README: mAP50histórico82,30%, no Accuracy; integraciónFDIfigura como pendiente. La prueba adicional a640del script original no reprodujo esas cifras en las50panorámicas completas; no equivale a repetir el conjunto original de entrenamiento/validación ni demuestra calidad en recortes.

## Reproducción y límites

prepare_dataset.py crea derivados y manifiesto; train_local.py ejecuta el ajuste local con carga restringida de la fuente y bloqueo de red; evaluate_trained.py guarda predicciones y compara en la misma validación; build_report.py produce este informe, CSV y figuras. Versiones del runtime en los lockfiles del proyecto. Se fija semilla, pero MPS ha advertido de operaciones no deterministas: no se promete reproducibilidad bit a bit.

La opción de la aplicación es experimental. No hay revisión humana de los outputs, validación externa por paciente, calibración clínica ni evidencia para emitir diagnósticos definitivos o tratamientos. No se ajustó el umbral para convertir resultados bajos en verdes.
