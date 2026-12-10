# Arquitectura del MVP

La interfaz `app.py` utiliza `rag_app.run_query` y el corpus congelado.

1. Query: clasificador original y controles de dominio, ambigüedad y personalización.
2. Retrieval: reformulación, embeddings Ollama, coseno + SQLite FTS5 + RRF, reranking.
3. Configuración D: índice V2, 40 candidatos, cinco resultados, uno por página.
4. Context: contexto IADT y Evidence Validation V3 originales.
5. Semantic Sufficiency: unknown sin adjudicación explícita ligada a consulta y evidencias.
6. Generation Guard: compatibilidad, fuente, integridad, revisión y suficiencia.
7. Con registro de revisión y autorización: generador estructurado y auditoría de citas.
8. Revisión vinculada de paráfrasis/traducciones antes de publicar; en su ausencia, abstención.

No se han ajustado recuperación, chunking, clasificadores ni validadores históricos en
el cierre. Los experimentos negativos NLI y Qwen siguen separados y no autorizan respuestas.
Las restricciones de fuente se aplican al pool recuperado; perder una fuente allí no
prueba su ausencia del corpus. El clasificador tiene cobertura lingüística limitada.

## Contratos y confianza

`metadata` describe el documento; `stored_chunk_metadata` conserva el origen persistido;
`chunk_metadata` es clasificación dinámica; `evidence_validation` registra estados y motivos.
Candidate no significa verificado. El registro local `clinical_review_store.py` enlaza
PDF, fragmento, metadatos, pregunta, plan y revisión mediante hashes. No altera el corpus,
no convierte exclusiones históricas en aprobaciones ni acepta instrucciones desde PDFs.
Estos hashes detectan cambios; no prueban identidad ni impiden falsificación por el operador.

`structured_generation.py` exige una herramienta de salida JSON con afirmaciones ES y
citas originales. `grounded_answers.py` alinea citas exactas con offsets Unicode, verifica
IDs/componentes y separa estructura de entailment. Publicar paráfrasis/traducción requiere
revisión semántica exacta; el campo language=es no prueba calidad lingüística.
El adaptador Bedrock está desactivado por defecto y no crea cliente antes de sus guardas.
La configuración remota por sí sola no acredita revisión ni autorización económica.

`pdf_preview.py` valida ruta y página física; usa Poppler con timeout y fallback PDFium.
Vista de página y descarga sirven para inspección, sin certificar tablas ni procedencia.
La UI distingue candidato, pendiente y excluido. Errores locales se presentan como abstención.
`pilot_replay.py` lee exclusivamente los doce registros sintéticos históricos, sin API.

## Evaluación documental aislada

`prepare_documental_evaluation.py` crea 24 casos de desarrollo, sin aprobarlos.
`documental_metrics.py` separa comprobaciones deterministas de juicios IA/humanos
ligados a hash de manifiesto y payload. Sin juicio, devuelve null y cobertura.
`evaluate_documental_e2e.py` ejecuta la misma ruta RAG sin registro aprobado; registra
etapas observadas, resultados y hits de referencias seleccionadas. No usa el holdout.
Generador y validación de citas permanecen not_run cuando la guarda bloquea.

`documental_pilot.py` prepara los payloads exactos y una propuesta de autorización;
por defecto solo dry-run. Para gastar exige autorización nueva, revisión de procedencia,
fidelidad editorial y permisos de cada fuente, revisión de cada caso, precios recientes,
flag del paquete y flag de ejecución. El ledger exclusivo se crea y sincroniza antes de
construir cliente o enviar cada intento. No hay reintentos ni reanudación del mismo paquete.
Cada respuesta/error se conserva antes del siguiente intento; errores o reserva excedida
detienen la ejecución. El SDK usa cero reintentos. El resultado nunca se publica clínicamente.
La estimación por bytes y tarifas no es un límite duro de facturación de AWS.

## Investigación remota autorizada posterior

`bedrock_research.py` aporta el contrato request/assess y presupuesto acumulado con reserva
conservadora de hasta 9 USD de los 10 autorizados, dejando 1 USD de margen. Cada intento
se manifiesta y registra antes de la llamada, sin reintentos; solo resultados completados
pueden reutilizarse. El flujo de investigación está separado de la publicación clínica.
`run_bedrock_priority.py` ejecuta suites fijas; `score_documental_priority.py` reproduce
juicios IA manualmente inspeccionados y ligados a hashes, no funciona como juez automático.

`bedrock_recorded_query.py` adapta las extracciones archivadas al merge existente con
anclaje de fuente. La opción UI está apagada y no llama a AWS; preguntas fuera de la
suite conservan baseline. `evaluate_bedrock_e2e.py` compara las dos rutas sin gasto remoto.
P0/P3 quedan experimentales; un sufficient/entailment del modelo no sustituye adjudicación
humana, integridad o guardas. Resultados y defectos: BEDROCK_RESULTS.md.

## Evaluación con referencias humanas

Trece contextos adjudicados por el usuario:10 A/2 I/1 F, para preguntas documentales
exactas y con cambios de criterio preservados. La revisión técnica del asistente de
fuentes está separada de la segunda pasada clínica humana, todavía no recibida.
`evaluate_human_references.py` exige hashes de consulta y contexto y verifica la caché
contra el ledger; no propaga A a aprobación de respuestas ni a la guarda de producción.

La nueva prueba local Qwen3:1.7B produjo0/13 contratos válidos: abstenciones con
afirmaciones y citas alteradas. Se conserva como resultado negativo, sin integración
clínica. Los resultados Nova reutilizables cubren solo3/13 contextos, todos positivos.
No se evalúa holdout ni se modifican corpus/validadores. Nueva inferencia AWS:0;
generación clínica apagada. Informe: data/experimentos/human_reference_20261205/report.txt.

La UI añade aviso de vigencia AAPD: copia local revisión2022 y edición editorial2026,
sin reemplazar el corpus. El aviso usa source_quality.py y registro de hash separado;
si cambia el PDF, exige repetir cotejo. No habilita generación ni concede permisos.
Suite final107 tests PASS. Estado actual en PROJECT_STATUS.md.
