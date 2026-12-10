# Evaluación documental preparada · 5 de diciembre de 2026

24 casos nuevos de desarrollo; cinco documentos y 27 apariciones de fragmentos (9 EN,
18 ES). Expectativas IA provisionales: 20 respuestas y 4 abstenciones, suponiendo solo el
contexto seleccionado. Esto no autoriza generación ni sustituye revisión humana.
Los seis paquetes clínicos anteriores se inspeccionaron y conservan sus estados pendientes.

## Archivos locales

En `data/documental_evaluation_v1/`:

- `manifest.json`: preguntas, textos, hashes, páginas, organizaciones, componentes,
  afirmaciones permitidas/no fundamentadas, negaciones, condiciones, expectativas y permisos.
- `adjudication.csv`: campos humanos vacíos por hecho de referencia; sin importación automática.
- `documentary_inspection.json`: inspección IA de texto y página; no revisión clínica.
- `requests.json`: payloads exactos propuestos, incluidos esquema, prompt y texto a transferir.
- `authorization_proposal.json`: proveedor, región, propósito, hashes, límites y aprobaciones
  pendientes por fuente/caso. Ninguna autorización nueva concedida.
- `preflight.json`: bloqueo comprobado antes de crear cliente.
- `semantic_judgment_template.json`: plantilla de revisión semántica vinculada a manifiesto/payload.
- `generation_metrics_pending.json`: cero intentos; métricas de generación sin medición.
- `e2e_local.json`: recorrido real local de los 24 casos.
- `final_verification.json`: comprobaciones técnicas e integridad histórica.

Estos activos contienen fragmentos y quedan fuera de Git. No se redistribuyen PDFs ni textos
sin revisión de derechos. El builder se niega a sobrescribir un directorio ya existente.
Hay dependencia entre casos/páginas; no es holdout independiente. Se comprueba ausencia
de preguntas exactamente duplicadas, sin afirmar independencia semántica.

## Métricas y denominadores

`documental_metrics.py` no llama a modelos. Esquema y validez estructural se calculan sobre
intentos; cita válida exige ref real y offsets/quote coincidentes con el texto original.
Cumplimiento de fuente se calcula por cita con restricción explícita; no se atribuye éxito
a abstenciones sin citas. No comprueba autoría editorial del PDF.

Cada autoridad (`ai_assisted` o `human`) se calcula por separado con identidad/fecha/razón,
hash del manifiesto y hash del payload. Juicios desactualizados no se aplican. Duplicados y
valores no booleanos se rechazan. Se informa valor, n juzgado, n elegible y cobertura;
null significa desconocido. Las métricas semánticas se limitan a payloads con esquema válido,
con fallos operativos/estructurales informados por separado.

| Métrica semántica | Unidad y denominador juzgado |
|---|---|
| Citation precision | Enlaces cita→afirmación que realmente la sustentan / enlaces juzgados |
| Citation recall | Afirmaciones sustentadas por sus citas / afirmaciones juzgadas |
| Claim faithfulness | Afirmaciones supported / afirmaciones con relación adjudicada |
| Unsupported / contradiction rate | Afirmaciones unsupported / contradicted por separado |
| Completeness | Hechos de referencia cubiertos / hechos juzgados; incluye abstenciones |
| Relevance | Afirmaciones pertinentes / afirmaciones juzgadas |
| Negation / conditional preservation | Restricciones conservadas / restricciones juzgadas |
| Translation fidelity | Afirmaciones con soporte EN/no ES fielmente traducidas / juzgadas |

Abstention precision/recall compara estado con referencias provisionales entre payloads
válidos; se muestra el número de intentos fallidos/inválidos excluidos, sin convertirlos en
aciertos. Operational success es respuestas del proveedor / intentos, incluso con esquema
incorrecto. Latencia incluye todos los intentos medidos; p95 usa rango más cercano. Tokens y
coste muestran cobertura de uso disponible, sin asumir coste cero si falta usage.
El campo language=es y la cobertura de component_ids son estructura, no prueba semántica.

```bash
python documental_metrics.py --output /tmp/dental-pending-new.json
# Tras un piloto autorizado y adjudicación, sobre archivos nuevos:
python documental_metrics.py --results data/documental_evaluation_v1/results.json \
  --judgments /ruta/juicios.json --output /tmp/dental-scored-new.json
```

## End-to-end local observado

24/24 abstenciones: 11 documentación no verificada, 5 fuente no disponible según guarda,
3 requieren aclaración y 5 fuera de dominio. Recuperación completada: 16/24, todos con
fragmentos. Hit de referencia seleccionada: chunk 4/24, página 8/24, documento 15/24;
entre los 16 que recuperan: 4/16, 8/16 y 15/16 respectivamente. No es Precision@K ni recall
exhaustivo: hay otros fragmentos sin juicio de relevancia. No se afinó tras observarlos.
Generador y auditoría de citas: no ejecutados. Holdout sin evaluar ni modificar.

```bash
python evaluate_documental_e2e.py --output /tmp/dental-e2e-new.json
python documental_pilot.py  # dry-run bloqueado, cero llamadas
```

## Propuesta de segundo piloto, sin ejecutar

24 payloads exactos, Nova 2 Lite desde eu-west-1, salida máxima 1000 tokens por intento,
cero reintentos, techo local propuesto 1 USD. Reserva estimada 0,191736798 USD con tarifas
históricas, pendientes de reverificar. No es garantía de factura. Falta revisión de origen,
fidelidad y permiso de transferencia de las cinco fuentes y revisión de los 24 casos.
La identidad bibliográfica Deep Caries existe, pero el PDF local es reconstrucción ReportLab
sin cotejo editorial. No se declara falso ni original verificado. Los avisos de uso ADA no
resuelven por sí solos permiso para enviar textos a un proveedor de IA.

No editar las etiquetas para forzar aprobaciones. Conservar manifest/requests/propuesta y
registrar una autorización nueva, vinculada y explícita solo después de completar revisiones.
El contrato `approved_evidence` del request no implica que estos payloads pendientes estén
aprobados: es el nombre heredado del campo; el ejecutor bloquea el envío hasta la revisión.
No hay nuevas llamadas autorizadas en esta entrega.

Control de separación final: cero páginas compartidas con holdout y cero vecinas inmediatas.
Un borrador inicial usaba SECIB93 e IADT79 (reservada/vecina); quedó descartado y conservado
en `data/experimentos/documental_evaluation_draft_superseded_20261205/`. Se sustituyeron
antes de cualquier generación remota; no se evaluó el holdout ni se modificaron sus etiquetas.

## Investigación posterior autorizada

La autorización adicional de 10 USD se ejercitó después de esta preparación, mediante
un ledger separado. Se evaluaron tres extractos textuales mínimos de la publicación
primaria Deep Caries con CC BY 4.0 comprobado, sin aprobar ni enviar el PDF reconstruido.
La propuesta original de 24 casos sigue sin ejecutarse por permisos/revisiones pendientes.
Las métricas de los seis casos primarios por variante sí están disponibles en
`data/experimentos/bedrock_priority_20261205/P2_generation*_metrics.json`, con juicios GPT
provisionales separados de humanos null. Ver BEDROCK_RESULTS.md.
