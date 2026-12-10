# Experimentos Bedrock autorizados · 5 de diciembre de 2026

Se completaron **138 solicitudes únicas**, sin errores del proveedor ni reintentos, bajo
la nueva autorización adicional de 10 USD. Estimación por uso reportado: **0,108302711 USD**;
183.668 tokens de entrada y 12.547 de salida. Reserva conservadora acumulada:0,658231244 USD.
Quedan 8,341768756 USD disponibles después de reservas y margen de seguridad de 1 USD.
La diferencia entre gasto estimado y presupuesto no es una obligación de consumirla.
El piloto sintético anterior de 0,0098648 USD se conserva separado: total histórico estimado
0,118167511 USD, sin afirmar factura definitiva ni aplicación efectiva de créditos.

Modelo: `eu.amazon.nova-2-lite-v1:0`, entrada eu-west-1. Perfil ACTIVE comprobado mediante
API de lectura. [Ficha oficial y destinos EU](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-2-lite.html).
Tarifas verificadas en la [lista oficial de Irlanda](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/eu-west-1/index.json):
0,374 USD/millón de tokens de entrada y3,157 USD/millón de salida. No se modificaron IAM,
plan ni infraestructura. Se conservaron solicitudes, respuestas, request IDs, uso y hashes.

## Permisos y metodología

La [publicación primaria Deep Caries](https://link.springer.com/article/10.1007/s00784-025-06727-1)
declara CC BY 4.0 en Rights and permissions. Se usaron únicamente extractos textuales mínimos
R1.1/R2/R4, con atribución, licencia y aviso de normalización de espacios. Snapshot y hashes
quedan en el experimento. No se enviaron PDFs completos, pacientes, documentos privados ni
las otras fuentes del corpus cuyos permisos siguen sin establecerse. El PDF local reconstruido
no queda verificado por este hallazgo; la extracción primaria es un artefacto separado.

Referencias principales de cada suite fijadas antes de inferir con su evaluador Nova,
provisionales IA. La anotación auxiliar multidimensional es parcial y se fijó antes de
inspeccionar las salidas; no es una referencia humana completa. No se usan predicciones Nova
como verdad para evaluar Nova. Los juicios de afirmaciones generadas se contrastan con
la fuente y se identifican como inspección GPT provisional; no son revisión humana clínica.
Holdout sin evaluación, cambios ni tuning. No hay significancia poblacional ni independencia
entre casos que comparten texto. Los resultados desfavorables se mantienen.

| Fase | Casos | Resultado observado |
|---|---:|---|
| P0 suficiencia |24| TP11/FP1/TN12/FN0; precision sufficient 0,9167; recall 1; decisión 24/24 |
| P1 extracción de consulta |70| Tema23/24 y fuente6/6 en desarrollo; AAPD 15/15 históricas detectadas |
| P2 generación con plan guiado |6| Estado6/6; contrato completo5/6;3 respuestas y3 abstenciones |
| P2 única variante con plan neutral |6| Estado6/6; contrato completo4/6;3 respuestas y3 abstenciones |
| P3 relaciones ficticias |20| Acuerdo20/20; contradicciones 9/9; cero falsos entailments observados |
| P3 afirmaciones documentales y mutaciones |12| Acuerdo12/12 con referencias GPT;9 afirmaciones emitidas y3 mutaciones |
| P4 pipeline local, dos variantes |70×2| Con fragmentos: baseline14/70, Nova archivado26/70; ambas 70 abstenciones |

## Interpretación y decisiones

**P0 no se promueve al guard.** Los baselines conservador y por componentes devolvieron
cero positivos en estos mismos24 casos. Nova mejora cobertura, pero CC02N fue falso
sufficient: el texto no contiene NNT a diez años e intervalo solicitados. Entre los seis
pares documentales primarios: TP3/FP1/TN2/FN0. Los 18 sintéticos son más sencillos. No se
compara ese0,9167 directamente con el antiguo challenge150 ni se afirma fiabilidad clínica.
Detectó el único conflicto explícito entre reglas de esta suite; n=1 es insuficiente.

P1 mejora acuerdo temático del baseline 16/24 y del merge local Qwen 19/24 hasta 23/24 en
este desarrollo, también23/24 con el merge conservador. De39 antiguos unknown reconoce
tema en 20, sin que reconocimiento equivalga a corrección. La negación explícita de N24
se pierde. La extracción inventa organización sin mención comprobable en 28/70 consultas;
el anclaje existente descarta esas entidades antes de filtrar. Se integra solo reproducción
experimental opcional de consultas evaluadas, sin AWS y apagada por defecto. Consultas
nuevas conservan el baseline. No se anuncia un extractor general clínicamente validado.

P2 muestra límites de utilidad: CC01 omite la alternativa conservadora en ambas variantes;
CC01N neutral se declara abstención pero emite una afirmación, rechazándose el contrato.
El primer plan contenía afirmaciones esperadas, por lo que su resultado está muy guiado;
la única variante neutral elimina ese andamiaje y no mejora el resultado. No se abre otro
ciclo de ajuste. La inspección GPT registra completitud de hechos4/5 y3/5 respectivamente;
preservación de todos los grupos de condiciones1/3 en ambas. Citas válidas no compensan
componentes o condiciones omitidos. Las afirmaciones emitidas contrastadas resultaron
apoyadas y reconociblemente españolas, con una forma defectuosa («dentín»); esto no prueba
calidad clínica general de traducción. Juicios humanos: pendientes/null. Motivos de abstención
son texto libre y no tienen auditoría exhaustiva de todas sus afirmaciones internas.

P3 funciona en estos controles, pero un clasificador de entailment no mide completitud.
La ausencia de un comparador o componente puede coexistir con afirmaciones individuales
apoyadas. Tampoco dos modelos que coinciden constituyen validación clínica independiente.
No se promueve el validador semántico como autorización automática de publicación.

P4 usa las extracciones archivadas, sin repetir llamadas, con el mismo índice/reranker/
contexto/V3/suficiencia conservadora/guard. Generador y auditoría de citas no se ejecutan
en la ruta clínica porque faltan revisiones humanas vinculadas. Recuperar más fragmentos
no demuestra mayor pertinencia. Se demuestra integración y fallo seguro; la utilidad clínica
end-to-end sigue pendiente. Los borradores reales de evaluación no se publican en la demo.

## Reproducción y registro

Todo está en `data/experimentos/bedrock_priority_20261205/`, ignorado por Git. `budget.jsonl`
es el ledger acumulado durable; no borrarlo. Hay suites, reportes por fase, métricas y juicios
separados por autoridad, latencias, snapshots y código congelado. Los hashes de manifiestos
usan JSON canónico; el hash de código del ledger corresponde al digest de su texto serializado.
Los hashes de archivos de la entrega se registran aparte como SHA-256 de bytes.

`bedrock_research.py` está apagado por defecto; solo permite entradas manifestadas con permiso,
precios recientes y límite global de intentos/reserva. Reanudar una respuesta completada usa
caché; una reserva fallida/incierta nunca se reintenta. Ninguna fase autoriza publicación clínica.
No repetir fases completas que ya tienen reporte. Ver [HANDOFF_NEXT.md](HANDOFF_NEXT.md).
