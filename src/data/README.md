# src/data

Este proyecto es un **RAG documental**, no un modelo entrenado sobre `train.csv`/`test.csv`; por eso no existe un split
convencional. Aquí solo se publica lo que se puede redistribuir sin riesgo:

| Archivo | Contenido |
|---|---|
| `protocolos_manifest.json` | Nombre, tamaño y SHA-256 de los 9 PDFs del corpus (los PDFs **no** se incluyen: derechos de terceros). |
| `metadata.json` | Metadatos de los documentos (organización, tipo, idioma). |
| `preguntas_demo.txt` | Consultas de ejemplo para probar la plataforma. |

**No incluidos a propósito:** los PDFs, los índices SQLite (`indice.sqlite3`, `indice_v2.sqlite3`, que contienen extractos
de los PDFs), los conjuntos con texto de fragmentos y el holdout reservado. Para reproducir, coloca tus copias legítimas de
los PDFs en `src/data/protocolos/` (comprueba su SHA-256 con el manifiesto) y reindexa con `src/index_v2.py`.
Las radiografías del módulo Vision (DENTEX, CC BY 4.0) tampoco se redistribuyen.
