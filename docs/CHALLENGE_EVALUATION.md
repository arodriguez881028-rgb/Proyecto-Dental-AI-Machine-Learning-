# Evaluación comparativa reproducible

Entrada: `data/challenge_dataset_v1_provisional.json`, objeto con `manifest` y `cases`.
Cada caso tiene `id`, `category`, `question`, `chunk_id`, `source`, `page`, `passage` y `labels`.

Contrato de etiquetas original: `clinical_incompatibility` = compatible/incompatible/indeterminado;
`source_compatibility` = compatible/incompatible/sin_restriccion;
`semantic_relevance` = entero 0/1/2; `semantic_sufficiency` = suficiente/insuficiente;
`pharmacological_risk` informado; `human_verified` booleano; `annotation_reason` no vacío.
Se normalizan acentos y guiones bajos únicamente en copias en memoria. El dataset no se reescribe.
No se aceptan etiquetas pendientes ni se derivan de predicciones.

El evaluador comprueba 150 pares, IDs/preguntas únicos y correspondencia con el corpus
exportado en texto, página, documento y metadatos. Ejecuta las funciones reales
`query_utils.classify_query` y `evidence_utils_v2/v3.validate_passage` sobre copias independientes.
Los motivos clínicos y de fuente se contabilizan por separado. Los 65 indeterminados
quedan fuera de la matriz clínica; los casos sin restricción quedan fuera de la matriz de fuente.
Los denominadores vacíos producen `null`, no éxito artificial.

```bash
source .venv/bin/activate
python -m py_compile evaluate_challenge.py
python -u evaluate_challenge.py
```

La ejecución escribe los tres archivos solicitados: `evaluacion_challenge.json`,
`evaluacion_challenge.txt`, `comparacion_challenge.txt` en `data/`. Incluye hashes, fecha UTC,
Python, configuración, filas individuales, motivos, categorías, latencia y transiciones.
El JSON contiene los detalles; los TXT contienen agregados comparativos.
No usar `tee data/evaluacion_challenge.txt`: el propio evaluador crea ese archivo sin sobrescribir.
Para repetir la ejecución sin tocar resultados históricos:

```bash
python -u evaluate_challenge.py --output-dir data/experimentos/challenge_replica_01
```

El evaluador descargado se conservó como `backups/challenge_preflight_*/evaluate_challenge_downloaded.py`.
La versión instalada añade controles de integridad, trazabilidad, métricas faltantes y protección
contra sobrescritura; no modifica los validadores congelados.

Las etiquetas son provisionales asistidas por IA, sin verificación clínica humana.
Las métricas describen concordancia con esas etiquetas, no precisión clínica demostrada.
La suficiencia semántica no se evalúa en esta comparación histórica.
