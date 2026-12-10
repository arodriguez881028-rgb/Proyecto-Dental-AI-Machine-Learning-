# Guion de presentación · 15 minutos

Presentación vigente: Dental_AI_Defensa_2026-12-10_v2.pptx. 12 minutos de contenido y transiciones, 3 de demo. Los tiempos orientativos suman unos 14 minutos, dejando margen.

Resultados Vision exploratorios sobre training público potencialmente visto. No presentarlos como validación independiente.

## 01. Dental AI

Knowledge y Vision

20 segundos. Presentar dos problemas independientes.

Fuentes: Brief del usuario

## 02. Dos problemas que requieren evidencia distinta

La búsqueda documental y la detección de imágenes tienen objetivos y referencias propios

35 segundos. Una búsqueda responde dónde está la evidencia. La detección localiza patrones aprendidos en imágenes. Evitar confundir ambos tipos de salida.

Fuentes: PROJECT_STATUS.md, evaluation/vision/VISION_MODELS_REPORT.md

## 03. Objetivos y alcance del prototipo

Prioridad: una demostración estable con resultados defendibles

30 segundos. Explicar que no se entrena ni se integra un generador no apto. La evaluación condiciona lo que la interfaz permite.

Fuentes: Brief del usuario, HANDOFF_NEXT.md

## 04. Una plataforma con dos módulos

Frontend común y artefactos de evaluación separados

35 segundos. Explicar que no se fusionan pesos, predicciones ni datasets.

Fuentes: platform_app.py, vision_adapter.py

## 05. Arquitectura general

La disponibilidad de un módulo no depende del otro

40 segundos. Knowledge usa Ollama y SQLite. Vision usa un worker CPU que solo carga un modelo cuando se solicita.

Fuentes: platform_app.py, rag_app.py:run_query, vision_worker.py

## 06. Knowledge conserva las fuentes originales

Corpus e índices congelados durante esta integración

35 segundos. Presentar ingesta previa: PDF, metadatos y fragmentos. La nueva interfaz no reindexa ni altera corpus.

Fuentes: ARCHITECTURE.md, rag_app.py, platform/checkpoints/before_hashes.json

## 07. Recuperación híbrida y ranking

La combinación semántica y léxica precede al reranking

40 segundos. Explicar coseno, FTS5 y RRF por rangos. Reranking añade reglas existentes. Ningún score es una probabilidad clínica.

Fuentes: hybrid_retriever.py, hybrid_utils.py, rerank_utils.py

## 08. La recuperación final encuentra la evidencia

Ocho positivos originales de una publicación, con referencias provisionales IA

45 segundos. Todos los componentes requeridos están presentes en esos ocho contextos. Esto mide disponibilidad de evidencia, no corrección generativa.

Fuentes: evaluation/evaluation_metrics.csv: final_original8_segments, data/experimentos/documental_e2e_20261206/retrieval_metrics.json

## 09. Oracle y Retrieved mantienen límites claros

Mismas 12 preguntas, con cambio de respondibilidad contextual en E12

50 segundos. Esquema perfecto y contrato bajo pueden coexistir. Comparar contenido en los ocho positivos originales. Retrieved tiene nueve positivos contextuales por evidencia adicional en E12.

Fuentes: DOCUMENTAL_E2E_RESULTS.md, evaluation/METRICS_REPORT.md

## 10. La generación permanece en NO-GO

Los fallos principales están en citas, completitud y una abstención innecesaria

50 segundos. Qwen local: 0/13 contratos. Nova P2: 5/6 y 4/6 según variante. En el microbenchmark Haiku nativo y Tool satisfacen los seis controles pero ese éxito sintético no resuelve el documental final.

Fuentes: evaluation/METRICS_REPORT.md, STRUCTURED_OUTPUTS_MICRO_RESULTS.md

## 11. Vision realiza detección de objetos

El checkpoint asigna las clases y las regiones de salida

40 segundos. Mostrar el orden real de clases. Distinguir cajas de segmentación y clasificación por paciente. No convertir confidence en certeza.

Fuentes: evaluation/vision/selected_model.json, vision_worker.py

## 12. Datos etiquetados para una comparación exploratoria

Training público potencialmente visto: no equivale a validación independiente

40 segundos. Se auditó training_data.zip completo:705imágenes de diagnóstico y3529anotaciones. La muestra50/262se fijó antes de inferir. No se recuperaron las particiones originales ni separación por paciente.

Fuentes: evaluation/vision/training_dataset_audit.json, evaluation/vision/exploratory_dataset_manifest.json, https://zenodo.org/records/7812323

## 13. Los 20 entrenamientos resuelven tareas distintas

Las clases reales permiten agrupar candidatos sin mezclarlos

40 segundos. Se deduplicaron copias por SHA-256. No comparar numeración con patología o morfología como si tuvieran la misma métrica objetivo.

Fuentes: evaluation/vision/models_comparison.json, evaluation/vision/model_files_inventory.json

## 14. YOLOv8s: selección provisional tras la comparación

Modelo05 · mayor mAP@50:95 observado; empate06 con pesos idénticos

55 segundos. Sobre50imágenes y262cajas de training público:AP50.9135/AP95.7672. Precision yrecall228/262;34FPy34FN. No son resultados independientes.11configuraciones únicas y550inferencias CPU. Input640,85.35MiB,11.137.148parámetros. Mediana69.49ms,N50,picoRSS542.64MiBdelworker excluyeOllama/equipo. No declarar ganador clínico.

Fuentes: evaluation/vision/exploratory_metrics.json, evaluation/vision/selected_model.json, evaluation/vision/selection_decision.json

## 15. Integración en una interfaz compartida

Los modelos se cargan al entrar en su recorrido de análisis

35 segundos. Enseñar la pantalla inicial real. Inicio no importa torch ni conecta a Ollama. Abrir el dashboard no recalcula inferencias.

Fuentes: platform_app.py, tests/test_platform.py, presentation/frontend_home.jpg

## 16. Demostración funcional

Tres minutos para recorrer Knowledge, Vision y evaluación

180 segundos. Knowledge: consulta Protocolo caries profunda y evidencia original. Si Ollama falla, usar reproducción archivada claramente identificada. Vision: panorámica pública local DENTEX o control sintético, ejecutar y mostrar cajas/scores. No fotografiar ni enviar la radiografía a servicios. Dashboard: mostrar denominadores y separar métricas históricas.

Fuentes: DEMO.md, presentation/DEMO_SCRIPT.md, platform_app.py

## 17. Seguridad y límites de uso

La integración conserva las restricciones de ambos módulos

40 segundos. Aclarar privacidad, guardas congeladas y procesamiento en memoria. Modelos y datos originales conservan sus hashes. Una puntuación no determina un diagnóstico o tratamiento.

Fuentes: vision_worker.py, vision_adapter.py, generation_guard.py, platform/checkpoints/final_verification.json

## 18. Conclusiones y trabajo futuro

La evaluación determina las capacidades que se muestran en la demo

40 segundos. Cerrar con el resultado defendible. Recuperación sólida en el conjunto final acotado y utilidad generativa baja. Vision funcional, con calidad independiente pendiente. Siguiente paso: recuperar particiones e independencia, no nuevos entrenamientos improvisados.

Fuentes: evaluation/METRICS_REPORT.md, evaluation/vision/VISION_MODELS_REPORT.md, PROJECT_STATUS.md
