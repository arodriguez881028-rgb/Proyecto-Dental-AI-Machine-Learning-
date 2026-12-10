# Model card del sistema

Dental AI es un prototipo educativo de recuperación documental odontológica. No hay
validación clínica ni capacidad demostrada de responder preguntas clínicas con fiabilidad.
Configuración operativa: recuperación D + V3 + guardas conservadoras, generación apagada.

Embeddings locales: `qwen3-embedding:0.6b`, Q8_0, 1024 dimensiones, artefacto observado
639150858 bytes. Sin reentrenamiento. Scores coseno/RRF/reranking no son probabilidades.
Clasificadores y validadores son reglas; V2 sigue como baseline. V3 conserva los fallos
clínicos/de fuente del challenge y añade alertas de dosis; no se declara ganador clínico.

## Experimentos preservados

La suficiencia operativa da unknown sin adjudicación humana vinculada. La regla experimental
por componentes tuvo precision sufficient 0,50 (dos positivos) y cobertura 18%.
El juez Qwen local tuvo 61 falsos sufficient y el híbrido 16 frente a labels IA provisionales.
NLI MiniLM ONNX falló 6/20 relaciones sintéticas y aceptó una contradicción en la auditoría
de paráfrasis. Ninguno se promueve a mecanismo de autorización. Qwen3:1.7b permanece como
extractor opcional de consultas, apagado; su salida puede contener errores y entidades
inventadas. El anclaje de organización reduce un fallo conocido, no acredita comprensión.

## Modelo generador

Nova 2 Lite, perfil `eu.amazon.nova-2-lite-v1:0`, invocado desde eu-west-1 en el piloto
sintético autorizado del 5 de diciembre. Doce intentos únicos: once respuestas, un rechazo
inicial de acceso sin causa confirmada. Cinco respuestas y seis abstenciones, esquema/citas
válidos 11/11 y estado coincidente 11/11 con referencias sintéticas. Coste estimado
0,0098648 USD; p50 1,330 s, p95 empírico 2,478 s entre respuestas. No se repitió el error.
Disponibilidad y calidad sintética no equivalen a precisión clínica. Inspección semántica IA,
sin revisión humana. Ver [PILOT_RESULTS.md](PILOT_RESULTS.md).

El contrato exige afirmaciones españolas y conserva las citas inglesas originales.
Una traducción plausible o una cita literal no demuestran fidelidad. La revisión semántica
vinculada sigue siendo necesaria para publicar paráfrasis y traducciones. Los mocks EN→ES
prueban integración; el piloto sencillo no mide calidad clínica bilingüe general.

## Paquete previo y límites

Hay 24 casos documentales nuevos de desarrollo preparados, 20 answer/4 abstention según
contexto seleccionado y etiquetas IA provisionales. No se han enviado al modelo. Las métricas
de faithfulness, traducción, completitud y precisión de citas permanecen null sin juicios.
El end-to-end local se abstuvo en 24/24 y completó recuperación en 16/24: muestra guardas,
no utilidad generativa. El clasificador tiene limitaciones EN y también en formulaciones ES.

La procedencia/licencia del corpus requiere revisión. El PDF local Deep Caries es una
reconstrucción ReportLab cuya fidelidad editorial no está verificada; la identidad de su
publicación existe. No tratarlo como original certificado. Holdout de 16 pares reservado,
sin tuning ni evaluación. No hay ensayos clínicos, métricas poblacionales ni generalización
justificada. El siguiente piloto requiere revisiones y nueva autorización; permanece apagado.

## Evaluación remota posterior bajo nueva autorización

138 solicitudes Nova completadas, 0,108302711 USD estimados. P0: precision sufficient
11/12, recall 11/11, un falso sufficient conservado, sin promoción al guard. P1: tema
23/24 y fuentes 6/6 en desarrollo, con 28 fuentes inventadas sin anclaje en 70 consultas
y una negación omitida. El anclaje existente descarta las fuentes; no se declara extractor
general fiable. Se ofrece únicamente replay experimental de consultas ya evaluadas.

P2: tres extractos primarios CC BY 4.0, seis casos por variante. Contrato completo 5/6
con plan guiado y 4/6 con plan neutral; omisión de componente y abstención inconsistente.
Completitud provisional GPT 4/5 y 3/5 hechos; preservación de grupos de condiciones 1/3
en ambas. La validez de citas no corrige esas omisiones. P3: 20/20 controles ficticios y
12/12 controles documentales/mutaciones coinciden con referencias IA; no revisión humana.
P4: ambas rutas se abstienen en 70/70; con fragmentos 14 baseline y 26 Nova archivado.

Los resultados reales de investigación se distinguen de mocks y del piloto sintético anterior.
No se promueven suficiencia/entailment a permiso de publicación. Traducción clínica general,
validación humana y utilidad independiente siguen pendientes. Ver BEDROCK_RESULTS.md.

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
