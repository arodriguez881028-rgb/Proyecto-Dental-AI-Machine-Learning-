# src/model

`production/` contiene el único modelo publicado:

| Campo | Valor |
|---|---|
| Archivo | `production/best.pt` (85,35 MiB) |
| SHA-256 | `d43a47350c2665109239fba631617bb0142e53d73057d1c40a32099e8abddbbc` |
| Arquitectura | YOLOv8s, 11.137.148 parámetros, entrada 640 |
| Clases | Impacted, Caries, Periapical_Lesion, Deep_Caries |
| Entrenamiento | 95 épocas (`args.yaml`, `training_results.csv`) |

**Estado: selección técnica provisional, no un modelo validado clínicamente.** Sobre 50 panorámicas públicas DENTEX
(262 cajas) obtiene mAP50 0,9135, mAP50:95 0,7672 y F1 0,8702 (conf. 0,25, IoU 0,50), pero esas imágenes son de
*training* público potencialmente visto en el entrenamiento: no hay evaluación independiente ni demostración de
generalización. Los pesos se cargan con `weights_only=True`, comprobación de SHA-256 y sin red
(ver `src/vision_worker.py`). No usar para diagnóstico.

Procedencia: modelo entrenado por Javier Alejandro Rodríguez (checkpoint del 2026-05-18). Los scripts de entrenamiento
y el dataset original no se incluyen en este repositorio. Datos públicos de referencia para la evaluación: DENTEX (CC BY 4.0).
