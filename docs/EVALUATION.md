# Resultados observados · 5 de diciembre de 2026

## Challenge provisional

150 pares, 150 IDs únicos, 150 preguntas distintas, 91 páginas y cinco documentos.
SHA-256 del dataset: `c7642a50fc621839c763d018d02900f54089f42ac6a22779218380e30d5c728a`.
300 validaciones efectivamente ejecutadas, sin recuperación ni llamadas externas.

| Dimensión | V2 | V3 |
|---|---:|---:|
| Determinados clínicos | 85/150 | 85/150 |
| TP / FP / TN / FN clínicos | 16 / 0 / 59 / 10 | 16 / 0 / 59 / 10 |
| Precision clínica | 1,0000 | 1,0000 |
| Recall clínico | 0,6154 | 0,6154 |
| F1 clínico | 0,7619 | 0,7619 |
| Specificity clínica | 1,0000 | 1,0000 |
| Balanced Accuracy clínica | 0,8077 | 0,8077 |
| TP / FP / TN / FN fuente, n=36 | 0 / 0 / 21 / 15 | 0 / 0 / 21 / 15 |
| Recall / F1 fuente | 0 / 0 | 0 / 0 |
| Precision fuente | indefinida | indefinida |
| Evidencia directa conservada | 51/51 | 51/51 |
| Directa compatible y respetuosa con fuente | 51/51 | 51/51 |
| Excluidos / revisión / candidatos | 34 / 116 / 0 | 34 / 116 / 0 |
| Indeterminados excluidos | 18/65 | 18/65 |
| Fragmentos con alerta de dosis | 5 | 12 |
| Autorizados para generación | 0 | 0 |

Cobertura de determinados: 56,67%. Revisión: 77,33%. Ninguna exclusión por fuente sin
restricción explícita. Los estados de los 150 pares son idénticos entre versiones.
Los 18 indeterminados excluidos no se interpretan como TP ni FP sin adjudicación.
La retención no implica pertinencia clínica validada o autorización de respuesta.

Los diez falsos negativos clínicos corresponden a cuatro casos de madurez radicular
(C022, C023, C030, C120) y seis de traumatismo (C036, C042, C115–C118).
Las quince restricciones de fuente fallan con «qué dice la guía de AAPD»: el patrón
congelado reconoce «según» y formulaciones similares, pero no esa construcción.
No se han cambiado etiquetas ni validadores para mejorar el resultado.

La auditoría (`data/challenge_integrity_audit.json`) confirma hashes de corpus y candidatos,
correspondencia de los fragmentos y ausencia de páginas compartidas con el benchmark
enriquecido inspeccionado. Hay una diferencia de trazabilidad: su manifiesto declara
83 páginas históricas excluidas; el benchmark enriquecido contiene 79 distintas.
La unión usada para reservar nuevos casos incluye también el CSV histórico (166 páginas
sumando el challenge). Esto no demuestra independencia semántica.

## Suficiencia y guardas

`data/evaluacion_offline_guard.json`: 150 unknown, cobertura de decisión semántica **0%**,
0 autorizados. Motivos principales: 100 documentación no verificada, 39 temática no
reconocida, 7 fuente no disponible, 4 aclaración. Los 39 casos revelan límites de cobertura
del clasificador por palabras clave; no acreditan que las preguntas estén fuera de odontología.
No se calcula accuracy excluyendo todos los unknown. No existe aún un modelo automático
útil de suficiencia clínica. La interfaz de adjudicación está implementada, pendiente de
revisiones reales. Abstenerse en todo no prueba utilidad ni seguridad general.

## Validación técnica

Pruebas unitarias e integración en `tests/`, sin servicios remotos. Cubren ambigüedad,
peso/edad, dentición, traumatismo, madurez, fuente, evidencia ausente, tablas de dosis,
prompt injection, error Ollama, generación remota bloqueada, citas inventadas,
omisión de negaciones, y un caso positivo sintético con revisión explícita.
La recuperación usa el índice real en modo lectura con embeddings simulados en tests.
Las pruebas positivas no convierten documentación real en verificada.

`data/smoke_retrieval_20261205.json`: tres consultas reales con Ollama local, cinco
fragmentos en cada una; cero llamadas de generación. No es una nueva evaluación de
ranking ni un benchmark end-to-end clínico. Streamlit se comprueba con AppTest.
La recuperación histórica, sus baselines y sus informes se conservan.

## Próximos experimentos

Reserva: `data/holdout_candidates_v1.json`, 16 candidatos de cuatro documentos, sin
páginas compartidas ni vecinas de desarrollo, filtro de Jaccard de 5-gramas <0,30.
Sin etiquetas ni evaluación. Las preguntas auxiliares necesitan redacción independiente,
control semántico y revisión por secciones antes de considerarse holdout útil.
No se usa para tuning. No hay un holdout clínicamente validado.

Pendientes: comparar métodos ligeros de suficiencia con abstención explícita y cobertura,
adjudicar casos independientes, evaluar citas de paráfrasis y generación real solo tras
autorización. No hay métricas de faithfulness, hallucination rate ni precisión clínica
end-to-end. Por dependencia entre observaciones y etiquetas provisionales no se afirma
significancia estadística ni generalización poblacional.

## Experimento acotado de suficiencia por componentes

Se implementó una alternativa ligera independiente en `semantic_sufficiency_experimental.py`:
comprobaciones literales de intención, tema, dentición, madurez, organización y traumatismo;
bloqueos ante tablas, comparaciones, negaciones, exclusiones y combinaciones no resueltas.
Se fijaron las reglas antes de una única ejecución; no se ajustaron tras ver resultados.
No usa embeddings ni servicios externos. No cubre todos los componentes clínicos posibles,
población, medicamentos, condiciones implícitas ni resolución semántica ES/EN.

`data/evaluacion_suficiencia_experimental.json` registra ambas alternativas y sus hashes:

| Método | Unknown | Decisiones | Predicciones sufficient | TP / FP provisionales |
|---|---:|---:|---:|---:|
| Operativo conservador | 150 | 0% | 0 | 0 / 0 |
| Experimental por componentes | 123 | 18% | 2 | 1 / 1 |

Experimental: 13 related_but_insufficient, 12 partially_sufficient, 2 sufficient.
Precision de sufficient = 0,50; recall global = 0,0196; F1 global = 0,0377,
contando unknown como abstención. En los 27 determinados por la regla: recall 0,1111,
F1 0,1818; estas métricas selectivas no deben ocultar la cobertura de 18%.
Los resultados describen concordancia con etiquetas provisionales, no verdad clínica.

C056 es el falso sufficient: compartir tema antibióticos y menciones de tratamiento no
resuelve los criterios concretos de selección solicitados. Ilustra pérdida de componentes
y distinción entre relevancia y suficiencia. **Decisión: no promover la regla a la guarda**.
Se conserva como experimento negativo reproducible. No se abre un ciclo de tuning sobre
estos mismos ejemplos. La variante operativa mantiene unknown sin adjudicación humana.

Frente a las 24 señales provisionales de dosis del dataset, las alertas V2 detectan
5 (19 omitidas) y V3 12 (12 omitidas), sin alertas adicionales sobre los 126 negativos.
Es detección de señales textuales, no sensibilidad clínica demostrada a riesgo farmacológico.

Verificación final de esta sesión: 42 pruebas automatizadas (unitarias, integración y
Streamlit), compilación de módulos nuevos y `pip check`. Tres consultas reales recuperaron
cinco fragmentos cada una, con latencias observadas 2,236 s, 0,116 s y 0,133 s.
RSS máximo del proceso Python: aproximadamente 76,1 MiB; no incluye el servidor Ollama
ni es una medición de memoria total del sistema. Con n=3 no se estima p95 operativo.

# Continuación semántica y MVP técnico

Esta sección añade experimentos; los anteriores permanecen intactos. Se comparan A/B
archivados con C juez local y D híbrido sin usar el holdout. Referencia: labels provisionales
IA, no gold standard. Informe completo: `data/experimentos/semantic_20261205/semantic_comparison.json`.

| Método | Coverage decisión | Precision sufficient | Recall global | F1 global | Riesgo selectivo | Falsos sufficient |
|---|---:|---:|---:|---:|---:|---:|
| A conservador | 0% | indefinida | 0% | 0% | indefinido | 0 |
| B componentes | 18% | 50% | 1,96% | 3,77% | 33,33% | 1 |
| C juez Qwen | 100% | 25,61% | 41,18% | 31,58% | 60,67% | 61 |
| D híbrido | 70% | 56,76% | 41,18% | 47,73% | 43,81% | 16 |

Coverage = proporción distinta de unknown; partial cuenta como decisión negativa en el
binario sufficient. Abstención del clasificador unknown: A 100%, B 82%, C 0%, D 30%.
No confundir con tasa de respuesta autorizada: **cero autorizaciones**.
Riesgo selectivo = errores binarios entre decididos. Riesgo entre sufficient: B 50%,
C 74,39%, D 43,24%. False sufficient rate entre los 99 insuficientes: B 1,01%, C 61,62%, D 16,16%.
Métricas selectivas completas, matrices y IDs se guardan en JSON; no se ocultan los unknown.

Latencia C: p50 1,884 s, p95 4,390 s; D reutiliza C, sin segundo juicio.
Python del juez alcanzó ~35,7 MiB RSS; Ollama informó ~1,215 GB de modelo cargado,
que no es una medición de RSS ni de memoria total del equipo. Los procesos NLI alcanzaron
~516–614 MiB. Hubo concurrencia local durante parte de la sesión: no son benchmarks aislados.

## Entailment, contradicción y citas

20 pares declarativos sintéticos: 14 correctos; recall contradicción 6/9. Con invariantes
conservadores de negación/condición, la auditoría acepta 6/8 paráfrasis respaldadas y acepta
una contradicción (S02: cerrado/abre). Se conserva ese fallo y no se promueve la auditoría
semántica como autorización. Las pruebas unitarias con mocks verifican el contrato y
los fallos seguros; no sustituyen esa medición del modelo real.

La latencia p50 de la auditoría sintética fue ~92 ms y p95 ~316 ms; incluye dos inferencias
por caso en el script. El challenge no tiene etiquetas de contradicción textual: allí
se registra no evaluable, sin usar incompatibilidad clínica como sustituto.

## Query understanding

24 ejemplos nuevos de desarrollo, labels explícitos provisionales IA:

| Variante | Acuerdo temático | Organización pedida, 6 casos |
|---|---:|---:|
| Baseline | 16/24 | no disponible en su interfaz |
| NLI | 5/24 | 0/6 |
| Extractor Qwen aislado | 15/24 | 5/6 |
| Baseline con completado Qwen | 19/24 | 5/6 |

El extractor reconoce tema en 39/39 antiguos unknown y AAPD en las 15 solicitudes históricas;
esto último mide extracción de entidad, no detección clínica de incompatibilidad.
Reconocer más temas no demuestra que todos sean correctos. Las dimensiones población,
dentición, madurez, traumatismo, organización, farmacología, negación y comparación se
conservan separadas en cada resultado; no hay referencia humana multidimensional completa.

La unión de los 39 y los 15 fallos contiene 46 consultas distintas. Junto a 24 nuevas,
se ejecutaron 70 extracciones. Latencia p50 ~3,686 s y p95 ~5,293 s.
Un caso operativo inventó SECIB sin mención del usuario: el resultado original se conserva.
Se añadió validación del anclaje de la entidad antes de filtrar documentos y un test específico;
no se cambian el prompt, las etiquetas ni las predicciones archivadas para ocultar el fallo.
La variante solo es una opción documental apagada por defecto.

## Holdout y end-to-end

`holdout_v1_ai_provisional.json`: 16 preguntas individuales sobre los mismos fragmentos
reservados, 13 indeterminados clínicos y 3 compatibles, 6 suficientes documentales y
10 insuficientes. Sin evaluación ni tuning. Cuatro documentos compartidos con desarrollo;
páginas/vecinas separadas, pero independencia por secciones o semántica no demostrada.
CSV de adjudicación humana disponible. No se llama gold standard.

Smoke end-to-end operativo de ocho consultas: cuatro controles correctos, dos consultas
con fragmentos recuperados, cero generaciones autorizadas; p50 ~0,383 s y p95 de rango
más cercano ~5,242 s. Los otros dos intentos documentales con opción semántica abstuvieron
por fuente, incluido el caso de entidad inventada. Estos fallos permanecen en el informe
`mvp_end_to_end.json`; una regresión dirigida posterior registra el arreglo de anclaje.
No es una evaluación poblacional de utilidad. Faithfulness, groundedness, hallucination
rate y métricas de generación clínica real permanecen sin medir.

## Instalación limpia

Venv temporal creado con Python 3.14.2 ARM64, instalación real desde requirements,
`pip check`, suite automatizada, quick_check de ambos SQLite, FTS5, Ollama y salud HTTP
Streamlit comprobados. Una consulta desde `/tmp` recuperó cinco fragmentos sin generación.
Freeze completo: `requirements-semantic.lock.txt`. Se conserva el entorno previo.
La verificación final incorpora los tests posteriores de UI, fuente inventada y adaptador.

Verificación final de la continuación: **58 tests PASS**, compilación de módulos y
`pip check` correctos en el venv limpio. Los 36 artefactos históricos/congelados incluidos
en el control de integridad conservan sus hashes. La regresión de fuente posterior
recupera cinco fragmentos y mantiene `generation_allowed=false`. Cero llamadas a AWS.

# Respuestas estructuradas y revisión vinculada

La siguiente iteración añade contratos de respuesta ES y registro local de revisión;
no sustituye la evaluación desfavorable de los modelos anteriores.

Verificación ejecutada: **76 tests PASS** en el entorno temporal, compilación y `pip check`
correctos. Informe: `data/experimentos/grounded_answers_20261205/verification.json`.
51 artefactos históricos/congelados incluidos en el control permanecen intactos.

Nuevas pruebas: trazabilidad por afirmación, alineación Unicode de citas, componentes
faltantes, referencias/citas inventadas, abstenciones, esquema/idioma declarado,
paráfrasis y traducciones sin revisión, cambios de PDF/texto/metadatos, selección de
fuentes revisadas y salida de proveedor truncada o inválida. El end-to-end positivo
EN→ES usa proveedor simulado y aprobaciones ficticias explícitas. **No mide calidad
clínica de un modelo ni calidad real de traducción.** Una cita exacta y cobertura por IDs
pueden ser estructuralmente válidas aunque el significado sea incorrecto; publicar sigue
requiriendo adjudicación y revisión semántica vinculadas.

Seis casos reales están preparados en `data/review_packets/clinical_v3/`, todos pendientes
de revisión humana. No se ha evaluado el holdout ni modificado el challenge. Los borradores
anteriores de este paquete se conservan, sin aprobaciones clínicas.

Estado histórico antes de la autorización: 12 solicitudes sintéticas inspeccionables, entonces preparadas pero no ejecutadas.
La estimación de reserva (~0,058 USD) usa tarifas públicas de Irlanda y un margen por bytes;
no es una factura ni una garantía de consumo. Se propone presupuesto local máximo de
1 USD, 12 intentos y ningún reintento automático, pendiente de autorización expresa.
Se han ejecutado exclusivamente dry-run y mocks; cero inferencias remotas reales.

# Piloto remoto autorizado: resultados observados

Se ejecutaron los doce intentos sintéticos: P01 AccessDeniedException; P02–P12 devolvieron
once salidas válidas sin repetir P01 ni usar reintentos automáticos. Cinco respuestas y
seis abstenciones, todas coincidentes con la referencia sintética entre las recibidas.
La disponibilidad operativa es 11/12; el rechazo no se oculta en una métrica semántica.

16.686 tokens de entrada + 1.148 de salida reportados: coste estimado 0,0098648 USD.
Latencia de respuestas p50 1,330 s y p95 de rango cercano 2,478 s. No es factura, estimación
poblacional, benchmark clínico ni revisión humana. Los originales ingleses se conservaron
en citas y las afirmaciones devueltas fueron españolas. Inspección semántica provisional IA.

No se usó el holdout ni se envió el corpus. Las predicciones locales desfavorables siguen
intactas y no son directamente comparables: este piloto usa otro dataset sintético muy
sencillo. Detalles, límites y artefactos en PILOT_RESULTS.md y generator_pilot/aggregate_analysis.json.

Verificación posterior al piloto: **77 tests PASS**, compilación e integridad de artefactos
previos correctas. Se añadió una prueba de captura de código/mensaje/request ID/estado HTTP
de errores del proveedor, mediante mock y sin repetir inferencias. Se verifican doce
intentos únicos, cero reintentos, payloads autorizados intactos y coste estimado <1 USD.
`generator_pilot/verification_post_pilot.json` conserva el resultado.

# Cierre documental del MVP

La disponibilidad del piloto sintético es 11/12; estructura y coincidencia de estado
11/11 entre respuestas recibidas, cinco respuestas y seis abstenciones. El error inicial
no tiene causa confirmada. Coste estimado 0,0098648 USD; p50 1,330 s y p95 empírico
2,478 s entre respuestas recibidas. El alcance de doce intentos está agotado.

Evaluación documental nueva: 24 casos de desarrollo, cinco documentos, 20 expectativas
answer/4 abstention provisionales IA. No se ejecutó el generador ni se enviaron fragmentos
al exterior. Métricas semánticas pendientes, separadas por autoridad y cobertura; citas
literales no se consideran entailment. Protocolo completo en
[DOCUMENTAL_EVALUATION.md](DOCUMENTAL_EVALUATION.md).

Recorrido real local: recuperación completada en 16/24, abstención en 24/24. Motivos:
11 documentación no verificada, 5 fuente no disponible según guarda, 3 aclaración, 5 fuera
de dominio. Referencia seleccionada localizada: chunk 4/24, página 8/24, documento 15/24.
Son hits limitados al contexto seleccionado, no métricas exhaustivas de relevancia ni
éxito clínico. Se conservan fallos de clasificación/idioma sin afinarlos sobre estos casos.
Holdout reservado, sin evaluación ni ajuste. Histórico y piloto sintético preservados.

Segundo piloto solo preparado: máximo 24 intentos, salida 1000 tokens, techo local
propuesto 1 USD, reserva histórica estimada 0,191736798 USD, sin reintentos. Pendientes
revisión documental, precios actuales y nueva autorización explícita. Dry-run bloqueado.

# Investigación Bedrock bajo autorización adicional de 10 USD

Se ejecutaron 138 solicitudes únicas y completadas; estimación 0,108302711 USD,
183.668 tokens de entrada / 12.547 de salida. Sin reintentos, sin modificar IAM/plan.
Fuentes: reglas ficticias, consultas no identificativas y tres extractos primarios CC BY 4.0.

P0: TP11/FP1/TN12/FN0 en 24 casos, cobertura 1; baselines congelados cero positivos.
Falso sufficient CC02N preservado. P1: tema 23/24 frente a baseline 16/24 y merge Qwen
19/24; fuente nueva 6/6, AAPD histórica 15/15, tema reconocido 20/39 unknown. Fuente
inventada en 28/70 consultas descartada por anclaje; N24 pierde negación.

P2: estado 6/6 en cada variante; contrato 5/6 guiado, 4/6 neutral. Inspección GPT de
completitud 4/5 y 3/5 hechos, condiciones 1/3 grupos en ambas. Esquema/cita válidos no
prueban completitud. P3: relaciones sintéticas 20/20 y documentales/mutaciones 12/12,
con referencias previas IA, no validación clínica. P4 local: fragmentos 14/70 baseline y
26/70 Nova archivado; ambos 70/70 abstenciones, generación bloqueada. Holdout sin evaluar.

Denominadores, variantes, costes/latencias y decisiones en [BEDROCK_RESULTS.md](BEDROCK_RESULTS.md).
No se comparan directamente los nuevos casos con el antiguo challenge150. No se repiten
experimentos para mejorar cifras. Suite final 94 tests PASS, dependencias e integridad
comprobadas. Registro local en bedrock_priority_20261205/ y documental_evaluation_v1/.

## Referencias humanas y evaluación local posterior

Autonomía vigente: continuar tareas autorizadas sin esperar nuevos OK. D01 y D05 fueron
confirmados A por el usuario para las preguntas documentales exactas. Referencia actual:
13 casos, 10 A / 2 I / 1 F; historial de P→A preservado. El cotejo técnico del asistente
abarca ocho páginas PDF y tres secciones editoriales, sin sustituir confirmaciones clínicas
humanas de segunda pasada (cero recibidas).

Evaluación reproducible con enlace exacto de consulta y fragmentos: conservador unknown
13/13; reglas experimentales sin sufficient; caché Nova solo3/13, todos positivos, con
3 sufficient correctos y sin negativos evaluables. En ambos planes generativos Nova,
2/3 salidas archivadas correspondientes cumplen contrato; suficiencia del contexto no
equivale a revisión semántica humana de esas salidas.

Piloto local nuevo Qwen3:1.7B, trece casos, planes neutrales sin respuestas de referencia
en el prompt:13 schemas válidos,3 citas alineables y0 contratos completos. Se abstiene
en13/13 y emite afirmaciones dentro de abstenciones; no se promueve ni se vuelve a afinar
en estos casos. Guardas de producción intactas. Nuevas llamadas/coste AWS de esta fase:0.
Suite final103 tests PASS y pip check correcto. Resultados, código y trazabilidad:
`data/experimentos/human_reference_20261205/report.txt`. Segundas pasadas humanas y
revisión de salidas siguen pendientes; la generación clínica permanece desactivada.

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
