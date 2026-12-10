# Data card

Corpus local congelado: nueve PDFs. Índice V1: 1025 fragmentos; V2: 872.
V2 es segmentación sensible a párrafos/frases, no comprensión estructural completa.
Las páginas almacenadas son números físicos del PDF, empezando en 1.

| Documento | V1 | V2 |
|---|---:|---:|
| 13406_chairside_guide_caries_lesions_permanent_teeth.pdf | 11 | 9 |
| Deep_Caries_Management_Guideline.pdf | 34 | 28 |
| GPC-3M-2023-Actualizacion.pdf | 500 | 414 |
| Guia_Antibiotico_Pediatria_paginas_38_39.pdf | 3 | 3 |
| Spanish-IADT-guidelines-FULL-new-REV-2.pdf | 223 | 207 |
| Tabla-dosis-antibióticos-pediatria.-v1.0..pdf | 21 | 17 |
| Tratamientos_No_Restauradores_Caries_ADA.pdf | 3 | 3 |
| bp_antibiotictherapy-2.pdf | 31 | 24 |
| gpc_631_abordaje_procesos_bucales_aemps_compl_2-2.pdf | 199 | 167 |

Organizaciones identificadas en metadatos: ADA, AAPD, IADT, SECIB, SEIP,
AEMPS-PRAN y EFCD-ESE-ORCA-DGZ. Dominios: caries, traumatología, cirugía,
antibioterapia y farmacología. La distribución está dominada por tres documentos.
Metadatos y mapas contextuales son provisionales. No se han certificado licencias,
procedencia editorial, fechas de vigencia ni derechos de redistribución.
Los nombres de organización no sustituyen esa comprobación.

Se conservan los 114 candidatos con etiquetas pendientes y los 150 pares transferidos
sin cambios. El challenge incluye 59 compatibles, 26 incompatibles, 65 indeterminados;
fuente: 21 compatibles, 15 incompatibles, 114 sin restricción; 51 directos.
Todas las etiquetas son provisionales asistidas por IA; cero verificaciones humanas.
No es gold standard ni holdout independiente. Solo cinco documentos aparecen allí.

Los 16 candidatos de reserva originales carecen de etiquetas y cubren cuatro documentos.
Duplicación semántica bilingüe y dependencia entre secciones siguen sin resolver.
No se añaden documentos al corpus durante estos experimentos. No se incluyen datos
de pacientes. PDFs, índices y exportaciones con texto completo no deben publicarse
sin revisar derechos. Las tablas farmacológicas desestructuradas no habilitan generación.

## Reserva completada sin modificar el challenge

Los 16 candidatos originales permanecen intactos. `holdout_v1_ai_provisional.json` añade
preguntas redactadas individualmente y anotaciones IA: 13 clínicamente indeterminados,
3 compatibles; fuentes 12 sin restricción, 2 compatibles y 2 incompatibles; suficiencia
6 suficientes documentales y 10 insuficientes. No se evalúa ni se usa para tuning.
La diversidad está limitada por la exclusión de páginas y vecinas: predominan bibliografía
y tareas de lectura documental. No es separación por documento ni evaluación ciega.
El CSV de adjudicación tiene campos humanos vacíos y nunca se importa automáticamente.

## Conjunto documental de desarrollo

`data/documental_evaluation_v1/manifest.json`: 24 preguntas nuevas sobre cinco documentos;
20 answer/4 abstention con alcance limitado al texto seleccionado, etiquetas IA provisionales,
cero aprobaciones humanas. 27 apariciones de fragmentos, nueve EN y dieciocho ES; no son
27 observaciones independientes. Incluye negaciones, excepciones, madurez, fuentes, evidencia
incompleta y comparaciones no sustentadas. No se usa el holdout para ajustar ni evaluar.
Se conservan los seis paquetes previos sin cambios. Fragmentos/paquetes están ignorados
por Git y no autorizados para envío externo.

Hallazgo de procedencia: Deep_Caries_Management_Guideline.pdf es una reconstrucción local
generada con ReportLab. La publicación bibliográfica existe:
[PubMed PMID 42018467](https://pubmed.ncbi.nlm.nih.gov/42018467/),
[PMC13102370](https://pmc.ncbi.nlm.nih.gov/articles/PMC13102370/). Eso no verifica que la copia
local reproduzca fielmente sus tablas/textos. No se reemplazó ni modificó el PDF/índice.
Quedan pendientes cotejo editorial, procedencia y permisos de transferencia. En ADA hay
un aviso de usos no comerciales, sin que esta auditoría determine permiso de envío a IA.
Las cinco fuentes del nuevo conjunto mantienen transferencia externa no autorizada.

## Extractos primarios con permiso comprobado

En la investigación autorizada posterior se comprobó CC BY 4.0 en la publicación primaria
Springer de Deep Caries (DOI 10.1007/s00784-025-06727-1). Se extrajeron tres textos mínimos
R1.1/R2/R4 del HTML editorial, con atribución/licencia/aviso de normalización. Son artefactos
de evaluación separados, sin sustituir el PDF reconstruido, reindexar ni certificar su fidelidad.
Las otras fuentes originales siguen sin permisos de transferencia establecidos y no se enviaron.
Las consultas de P1 son de desarrollo, no identificativas; P0/P3 añaden reglas ficticias.
Snapshots, referencias previas IA, preguntas y variantes se conservan sin tocar el holdout.
Ver BEDROCK_RESULTS.md para alcances y límites de la evaluación documental real ejecutada.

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

## Vigencia y procedencia detectadas en segunda pasada técnica

El PDF AAPD local declara revisión2022; la editorial publica [revisión2026](https://www.aapd.org/globalassets/media/policies_guidelines/bp_antibiotictherapy26.pdf).
No se sustituyó el corpus ni se cambiaron referencias. La UI muestra una alerta ligada
al hash del PDF y enlace editorial. No se adjudica equivalencia clínica entre versiones.
El PDF IADT local coincide byte a byte con la copia española enlazada en su web oficial;
esto no establece por sí solo vigencia ni derechos de envío externo.

Las [condiciones AAPD](https://www.aapd.org/terms-of-use/) no se interpretan aquí como
licencia de transferencia a IA. AAPD/IADT/SECIB permanecen sin envío externo autorizado
por esta auditoría. Todo se conserva como evidencia local. Verificación final107 tests
PASS, fuentes/índices/históricos intactos y cero nuevas llamadas AWS.
