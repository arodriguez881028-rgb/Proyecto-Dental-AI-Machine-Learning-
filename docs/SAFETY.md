# Seguridad y límites operativos

Uso educativo y documental. No introducir datos de pacientes ni usar el prototipo para
diagnóstico, prescripción o decisiones clínicas. No hay aprobación clínica del corpus.

La generación está apagada por defecto (`DENTAL_BEDROCK_ENABLED=false`), sin ID económico
ni registro de revisión configurados. Cambiar una variable no sustituye las guardas:
se requiere revisión contextual y de integridad por fragmento, suficiencia adjudicada para
la consulta/conjunto exacto y revisión semántica de la respuesta antes de publicar paráfrasis
o traducciones. Las tablas farmacológicas y la personalización conservan sus bloqueos.

Los PDFs, consultas y salidas del modelo son datos no confiables. No pueden autorizar
llamadas ni crear revisiones. El detector heurístico de instrucciones no acredita defensa
general contra prompt injection. Los registros deben proceder de un operador de confianza;
hashes vinculan contenido, pero no son firmas ni prueban identidad de quien aprueba.
No se promueven automáticamente etiquetas IA ni metadatos a verificaciones humanas.

Una cita exacta demuestra coincidencia textual. No prueba entailment, español correcto,
negaciones preservadas ni suficiencia. La ruta estructurada permite borradores, conserva
citas originales y exige revisión vinculada. Las vistas de PDF no certifican tablas,
licencias ni correspondencia con la edición editorial. La reconstrucción local Deep Caries
requiere cotejo con publicación primaria antes de considerarla fuente verificada.

## Inferencia y autorizaciones

Los doce intentos sintéticos ya autorizados están agotados: once respuestas y un
AccessDeniedException inicial de causa no demostrada. No se repitieron intentos. No se
transfirió el corpus. La UI reproduce registros archivados sin cliente AWS ni nuevo gasto.
Los ensayos negativos locales y todos los ledgers se conservan.

El segundo piloto está preparado en `data/documental_evaluation_v1/` y NO ejecutado.
Requiere nueva autorización económica para esos payloads exactos, revisión documental
por caso y de origen/fidelidad/permisos por fuente, autorización de transferencia, tarifas
recientes y ambos flags. La propuesta permite como máximo 24 intentos, 1000 tokens de
salida por intento y 1 USD de techo local estimado. Los destinos de inferencia del perfil
EU y condiciones del proveedor deben revisarse antes de autorizar transferencia.
El presupuesto local usa una reserva conservadora; no garantiza factura máxima AWS.

El ledger exclusivo y durable precede las llamadas; no se reintenta automáticamente ni
se borra el ledger para reiniciar cargos inciertos. Timeouts, errores del proveedor, formatos
inválidos o uso desconocido detienen la ejecución conservando resultados parciales.
Las respuestas de evaluación no se publican clínicamente. Los mocks usan fuentes ficticias
y aprobaciones ficticias dentro de temporales; nunca actualizan registros clínicos reales.

Credenciales fuera del repositorio: `.env`, `.runtime`, backups, PDFs, índices y fragmentos
están ignorados. No publicar estos activos sin revisar derechos. No registrar tokens,
credenciales temporales o cabeceras de autenticación. La configuración de AWS del usuario
no se incluye en artefactos de distribución. Esta fase no modifica IAM, planes ni permisos.

## Nueva autorización adicional de 10 USD

El usuario autorizó expresamente experimentación adicional y transferencia condicionada
a permisos. Se ejecutaron 138 solicitudes dentro de ese alcance: 0,108302711 USD estimados.
La publicación primaria Deep Caries declara CC BY 4.0; solo se enviaron extractos mínimos
textuales atribuidos. El PDF reconstruido y las demás fuentes no se dan por verificados.
No se enviaron pacientes/privados ni se modificaron IAM, plan o infraestructura.

El cliente de investigación exige suite/entrada manifestada, permiso, autorización, precio
reciente y modelo activo antes de llamar. Su ledger global reserva hasta 9 USD y conserva
1 USD de margen; no se reutilizan intentos fallidos/inciertos. La reproducción UI no llama
a AWS ni muestra los borradores clínicos reales de evaluación. Un falso sufficient y fallos
de contrato/condiciones impiden promover el modelo. Mantener el modo clínico apagado.
El antiguo paquete de 24 casos no se ejecutó: este alcance se registró por separado.
La autorización económica ya existe; la revisión humana clínica y los permisos restantes
siguen pendientes y no se inventan. BEDROCK_RESULTS.md describe resultados y limitaciones.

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
