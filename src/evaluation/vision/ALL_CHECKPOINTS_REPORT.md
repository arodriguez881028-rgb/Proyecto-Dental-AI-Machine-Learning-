# Comparación exhaustiva de checkpoints odontológicos locales

Se probaron los39 archivos originales best/last de20entrenamientos:36checkpoint hashes distintos, sin repetir copias idénticas.5pesos base COCO y5modelos Keras de ejercicios generales no son clasificadores odontológicos y se excluyen. La búsqueda adicional de20ZIP no halló otro modelo dental distinto: la copia Nano del ZIP ya estaba inventariada. Se inspeccionaron41hashes.pt distintos con carga restringida; ninguno tiene clases directas cuadrante1/2/3/4.

## Qué se probó

21checkpoints de patología sobre las mismas50imágenes y262cajas,11FDI sobre20imágenes de enumeración con referencias completas,2de morfología sobre esas20imágenes con clases derivadas de la posición FDI y2conjuntosFDI/patología sobre50imágenes.1410pares checkpoint/imagen; se reutilizaron720predicciones y se hicieron690nuevas inferencias, CPU secuencial. Todos son datos de entrenamiento público potencialmente vistos. Sin test independiente, pacientes auditables o validación clínica.

Métrica primaria dentro de cada tarea: mAP50:95, AP101puntos; confidence mínima0,001, NMS0,70. Conteos operativos a confidence0,25 y matchingIoU0,50. Diferentes tareas y soportes no forman un ranking global. Los modelos conjuntos se reducen a4patologías para la comparación de patología; eso no mide la calidad conjunta de FDI97.

## Resultado por tarea

### patologia_4

| Checkpoint | Input | mAP50 | mAP50:95 | Precision | Recall | F1 | TP/FP/FN |
|---|---:|---:|---:|---:|---:|---:|---|
| 06_dental_gpu_v5_final-2__last | 640 | 0.9224 | 0.7757 | 0.8736 | 0.8702 | 0.8719 | 228/33/34 |
| 05_proyecto_final_modelo__best | 640 | 0.9135 | 0.7672 | 0.8702 | 0.8702 | 0.8702 | 228/34/34 |
| 04_dental_gpu_v5__best | 640 | 0.8910 | 0.6920 | 0.7857 | 0.8397 | 0.8118 | 220/60/42 |
| 09_dental_gpu_v5_final__best | 640 | 0.8677 | 0.6759 | 0.8189 | 0.8282 | 0.8235 | 217/48/45 |
| 08_dental_gpu_v4_final__last | 640 | 0.8789 | 0.6623 | 0.7742 | 0.8244 | 0.7985 | 216/63/46 |
| 09_dental_gpu_v5_final__last | 640 | 0.8717 | 0.6555 | 0.7806 | 0.8282 | 0.8037 | 217/61/45 |
| 08_dental_gpu_v4_final__best | 640 | 0.7830 | 0.5996 | 0.7675 | 0.7939 | 0.7805 | 208/63/54 |
| 07_dental_gpu_v6_yolov8m__last | 640 | 0.6994 | 0.5209 | 0.7794 | 0.6069 | 0.6824 | 159/45/103 |
| 07_dental_gpu_v6_yolov8m__best | 640 | 0.6994 | 0.5150 | 0.7822 | 0.6031 | 0.6810 | 158/44/104 |
| 15_dental_gpu_v1__last | 640 | 0.1334 | 0.0923 | 0.3552 | 0.3931 | 0.3732 | 103/187/159 |
| 11_dental_cpu_v1__best | 640 | 0.1285 | 0.0888 | 0.3722 | 0.3779 | 0.3750 | 99/167/163 |
| 11_dental_cpu_v1__last | 640 | 0.1285 | 0.0888 | 0.3722 | 0.3779 | 0.3750 | 99/167/163 |
| 16_dental_gpu_v1-3__best | 640 | 0.1317 | 0.0885 | 0.3111 | 0.5153 | 0.3879 | 135/299/127 |
| 10_dental_gpu_v3_enriquecid__best | 640 | 0.1388 | 0.0884 | 0.3951 | 0.3092 | 0.3469 | 81/124/181 |
| 14_dental_gpu_v1-2__last | 640 | 0.1266 | 0.0792 | 0.5114 | 0.1718 | 0.2571 | 45/43/217 |
| 14_dental_gpu_v1-2__best | 640 | 0.1224 | 0.0779 | 0.2709 | 0.5076 | 0.3533 | 133/358/129 |
| 15_dental_gpu_v1__best | 640 | 0.1224 | 0.0779 | 0.2709 | 0.5076 | 0.3533 | 133/358/129 |
| 16_dental_gpu_v1-3__last | 640 | 0.1114 | 0.0738 | 0.4115 | 0.3817 | 0.3960 | 100/143/162 |
| 10_dental_gpu_v3_enriquecid__last | 640 | 0.1153 | 0.0738 | 0.3889 | 0.2137 | 0.2759 | 56/88/206 |
| 01_modelo2_patologia__best | 224 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0/126/262 |
| 01_modelo2_patologia__last | 224 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0/146/262 |

### FDI_32

| Checkpoint | Input | mAP50 | mAP50:95 | Precision | Recall | F1 | TP/FP/FN |
|---|---:|---:|---:|---:|---:|---:|---|
| 02_modelo1_fdi_panoramicas-2__best | 640 | 0.8473 | 0.3574 | 0.8274 | 0.8717 | 0.8490 | 489/102/72 |
| 03_detector_fdi_panoramicas-4__best | 640 | 0.7959 | 0.3427 | 0.7145 | 0.8164 | 0.7621 | 458/183/103 |
| 02_modelo1_fdi_panoramicas-2__last | 640 | 0.6830 | 0.2964 | 0.7228 | 0.7576 | 0.7398 | 425/163/136 |
| 12_modelo1_fdi-2__last | 640 | 0.4775 | 0.2729 | 0.8936 | 0.1497 | 0.2565 | 84/10/477 |
| 13_modelo1_fdi-3__last | 640 | 0.4775 | 0.2729 | 0.8936 | 0.1497 | 0.2565 | 84/10/477 |
| 17_modelo1_fdi_small__best | 640 | 0.5063 | 0.2728 | 0.8889 | 0.1283 | 0.2243 | 72/9/489 |
| 12_modelo1_fdi-2__best | 640 | 0.4669 | 0.2567 | 0.8229 | 0.1408 | 0.2405 | 79/17/482 |
| 13_modelo1_fdi-3__best | 640 | 0.4669 | 0.2567 | 0.8229 | 0.1408 | 0.2405 | 79/17/482 |
| 03_detector_fdi_panoramicas-4__last | 640 | 0.4982 | 0.2058 | 0.5000 | 0.5882 | 0.5405 | 330/330/231 |
| 19_modelo1_fdi__best | 640 | 0.3119 | 0.1741 | 0.5135 | 0.0677 | 0.1197 | 38/36/523 |
| 17_modelo1_fdi_small__last | 640 | 0.2898 | 0.1618 | 0.8750 | 0.0998 | 0.1792 | 56/8/505 |

### morfologia_4

| Checkpoint | Input | mAP50 | mAP50:95 | Precision | Recall | F1 | TP/FP/FN |
|---|---:|---:|---:|---:|---:|---:|---|
| 18_modelo1_morfo__best | 640 | 0.7733 | 0.3698 | 0.9726 | 0.1266 | 0.2240 | 71/2/490 |
| 18_modelo1_morfo__last | 640 | 0.5692 | 0.2965 | 0.9516 | 0.2103 | 0.3445 | 118/6/443 |

### FDI_patologia_97

| Checkpoint | Input | mAP50 | mAP50:95 | Precision | Recall | F1 | TP/FP/FN |
|---|---:|---:|---:|---:|---:|---:|---|
| 20_yolo_dentex_fdi_patologia-4__last | 1024 | 0.8247 | 0.6784 | 0.8750 | 0.7481 | 0.8066 | 196/28/66 |
| 20_yolo_dentex_fdi_patologia-4__best | 1024 | 0.7724 | 0.6044 | 0.7932 | 0.7176 | 0.7535 | 188/49/74 |

## Selección y cuadrantes

Candidato alternativo de patología: **06_dental_gpu_v5_final-2__last**, mAP50=0.922375,mAP50:95=0.775698,F1=0.871893. Mejora pequeña sobre05best(.7672AP95), solo descriptiva en50imágenes potencialmente vistas. Sigue sin predecir cuadrantes. No se convierte mAP en Accuracy.

El05best conserva cuatro patologías; su INFO.txt señala que no tiene last.pt. El06last es un checkpoint distinto y no una copia de05last. Ningún modelo de patología4 devuelve directamente cuadrante1–4. Los4nombres del modelo18 son Incisivos/Caninos/Premolares/Molares, no cuadrantes. Los seis modelos FDI32 y el20conjunto permiten obtener un cuadrante del código FDI predicho, pero eso es una tarea diferente del clasificador directo solicitado.

El código original referido en INFO.txt vivía en /home/javier/PROYECTO_FINAL/. No se recuperó una implementación local que produjera caries por cuadrante sin FDI. No se puede verificar la forma original de obtener esa salida ni la Accuracy recordada sin dicho código/modelo. No se entrenó un sustituto ni se inventó un resultado.

## Corrección de la interfaz

Se eliminó el fallback geométrico de describe_detections. Las filas antiguas con piezas17y43 se interpretan, si se elige un modelo FDI, como cuadrantes1y4; nunca vuelven a pedir guías. El modelo solo de patologías mantiene cuadrante sin asignar y lo indica explícitamente. Se versionó el estado para invalidar resultados antiguos y se reinició el servidor local para descargar módulos importados de versiones anteriores.

Scores32,98% y31,58% de una imagen no son Accuracy del modelo. Los colores conservan sus rangos originales; no se suben puntuaciones ni se cambia el umbral para mejorar la apariencia de la salida.

Código reproducible: evaluate_all_checkpoints.py, vision_all_models_worker.py y los manifiestos/cache completos. La tabla CSV incluye todas las filas; las evaluaciones previas se conservan.
