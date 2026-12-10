# Dental AI — plataforma Knowledge y Vision

6 de diciembre de 2026. Defensa prevista: jueves 10 de diciembre, aproximadamente 15 minutos. Nuevo alcance autorizado: integrar ambos módulos localmente, sin entrenamiento nuevo, inferencias remotas o publicación.

## Estado operativo

- **Frontend unificado:** `platform_app.py`, cinco páginas: Inicio, Knowledge, Vision, evaluación y arquitectura. Arranque: `./run_platform.sh`, loopback `http://127.0.0.1:8502`.
- **Knowledge:** reutiliza `rag_app.run_query` en modo extractivo. Consulta real comprobada: cinco fragmentos para «Protocolo caries profunda», sin generación. La aplicación anterior `app.py` permanece intacta. Ollama solo en loopback.
- **Vision:** adaptador ligero y worker CPU aislado, carga segura/perezosa, inferencia real local comprobada sobre control sintético y una panorámica pública. PNG/JPEG ≤10 MB y ≤16 MP, sin guardar uploads. Detecciones reales, sin diagnósticos ni tratamiento.
- **Candidato patología4 de la comparación previa:** `05_proyecto_final_modelo`, YOLOv8s, cuatro clases, 85,35 MiB, 11.137.148 parámetros. **Selección provisional técnica, sin ganador independiente demostrado.** Clases del checkpoint: Impacted, Caries, Periapical_Lesion, Deep_Caries. Input de entrenamiento guardado 640.
- **Inventario:** 20 entrenamientos, 68 archivos de pesos, 41 hashes distintos incluyendo copias/checkpoints/base. 12 entrenamientos de patología, seis FDI32, uno de morfología y uno combinado FDI/patología97. Los 20 best checkpoints se inspeccionaron con `weights_only=True` y allowlist, tras inspección estática.

## Evaluación

Knowledge conserva todos sus resultados históricos y su notebook ejecutado. Oracle/Retrieved: esquema 12/12 y 12/12, contrato 4/12 y 6/12, positivos utilizables 0/8 y 1/9. Generación clínica **desactivada, NO-GO**. La excepción de IDs sigue cerrada con STOP tras 1/6, contrato 0/1; no se reanuda ni se cambia su regla.

Vision conserva por separado checkpoint y última época de entrenamiento. No se comparan como equivalentes tareas o datasets distintos. Validation pública DENTEX descargada: 51 archivos, 50 imágenes únicas, un grupo de duplicados exactos y cero imágenes corruptas, sin anotaciones. El training público ya está auditado: 705 panorámicas/3.529 anotaciones de diagnóstico, sin corrupción ni duplicados exactos dentro de ese grupo. Evaluados 12 entrenamientos compatibles (11 configuraciones únicas, 550 inferencias) sobre las mismas 50 imágenes/262 cajas: modelo05 mAP50=0,9135, mAP50:95=0,7672; precision=recall=F1=228/262=0,8702, TP228/FP34/FN34. Empate con06 por pesos idénticos. Training potencialmente visto, sin separación original/paciente verificable: selección provisional, generalización no demostrada.

Notebook Vision: `evaluation/Dental_AI_Vision_Evaluation.ipynb`. Inventario, selección, informe y métricas en `evaluation/vision/`. El notebook reutiliza predicciones para evitar inferencias repetidas. El dashboard lee artefactos, sin recalcular modelos al abrirse.

## Entornos y verificación

El venv RAG permanece separado. El venv antiguo de YOLO apuntaba a un Python inexistente; el nuevo worker utiliza `.runtime/vision_env` y no modifica aquel entorno ni los pesos. La inferencia bloquea conexiones de red y no descarga pesos.

Las pruebas nuevas verifican navegación sin inferencias remotas, independencia de módulos, validación de imágenes, errores controlados y matching/AP. El último recuento histórico de 166 tests sigue siendo histórico, no una suite completa repetida en esta fase. Ver logs y `platform/checkpoints/final_verification.json` para comprobaciones efectivamente realizadas.

Corpus/índices, Generation Guard, ReviewStore, referencias humanas, resultados RAG y holdout se conservan. Cero llamadas AWS, commits o publicación. Materiales de defensa y capturas reales sin radiografías en `presentation/`. El estado previo de estos documentos se conserva en `platform/checkpoints/before_*.md`.

## Cierre verificado

11 pruebas dirigidas superadas; ambos entornos pasan `pip check`. Integridad SHA-256: los 68 pesos originales, los dos índices, app.py, Generation Guard, ReviewStore y métricas RAG conservan sus hashes. ZIP de validation intacto; ZIP de training auditado en lectura y hash completo registrado. Sin acceso al holdout. Evidencia: `platform/checkpoints/final_verification.json`.

Presentación vigente: `presentation/Dental_AI_Defensa_2026-12-10_v2.pptx`, 18 diapositivas editables, notas y guion de 15 minutos. Revisadas las 18 imágenes renderizadas; paquete, tablas y gráfico nativos validados. Apertura en PowerPoint nativo no comprobada. Versión inicial conservada como histórico. Guion actualizado en `presentation/PRESENTATION_SCRIPT.md`; demo en `presentation/DEMO_SCRIPT.md` y alternativa archivada en `presentation/offline_demo.html`.

## Localización mediante modelos FDI (vigente)

La interfaz ya no usa guías geométricas. Se probaron los seis modelos FDI32 y el modelo20 de97clases FDI/patología, con checkpoints cargados de forma restringida y CPU secuencial.

Opción principal para caries con cuadrante: **20_yolo_dentex_fdi_patologia-4**. Sus clases reales incluyen `21_caries`: el modelo predice la pieza21 y caries conjuntamente; el cuadrante2 se obtiene del primer dígito FDI. Se conserva etiqueta original, score, caja y pieza. No se asigna cuadrante por la posición en la imagen.

Alternativas independientes: **02_modelo1_fdi_panoramicas-2** solo para numeración dental y **05_proyecto_final_modelo** solo para patología. No se fusionan predicciones entre modelos. El05 no proporciona pieza/cuadrante; el02 no detecta caries. El20 tiene input1024 y su resultado es experimental.

Pruebas cuantitativas adicionales: seis FDI sobre20imágenes públicas de enumeración con referencias completas;20conjunto sobre50imágenes/262referencias de diagnóstico. El02 obtuvo el mayor AP95 FDI observado(0,3574). El20 obtuvo mAP95 de patología reducida a4clases0,6044. Cuadrante correcto186/188 entre cajas correctamente emparejadas por patología/IoU; no es accuracyglobal ni incluye omisiones. Todo es training público potencialmente visto, sin demostrar generalización ni calidad clínica. Informes y predicciones en `evaluation/vision/LOCATION_MODELS_REPORT.md`, `location_model_comparison.json/csv`, `joint_model_evaluation.json` y `joint_location_conditional_metrics.json`.

Colores: verde≥80%, amarillo70–<80%, rojo<65%, gris65–<70%. Reflejan score, no gravedad. Controles no anatómicos sin cuadrantes. Cajas e imágenes permanecen en memoria; no se guardan uploads ni se transmiten radiografías.

Nuevo código: `vision_location_worker.py` y `vision_location_adapter.py`. El worker original, los pesos y las evaluaciones anteriores permanecen intactos.19pruebas dirigidas superadas; log `platform/checkpoints/fdi_update/tests.log`. No ejecutar tests que abren holdout. La presentación v2 sigue reflejando la selección previa de patología05: esta actualización de localización está documentada aquí y en la demo, sin regenerar aquella presentación.

## Comparación exhaustiva completada (vigente)

Se evaluaron39archivos dentales best/last,36hashes distintos de20entrenamientos:21checkpoints de patología,11FDI,2morfología y2FDI/patología.1410pares checkpoint/imagen:720reutilizados y690inferencias nuevas, CPU secuencial. Informe: `evaluation/vision/ALL_CHECKPOINTS_REPORT.md`; resultados completos en `all_checkpoint_comparison.json/csv`; manifiesto de pesos en `all_checkpoint_registry.json`.

La búsqueda incluyó73archivos de pesos visibles en el home, carga restringida de41hashes.pt,444fuentes/configuraciones/notebooks y directorios de20ZIP. No apareció un clasificador entrenado con clases directas cuadrante1/2/3/4. Los pesos baseCOCO y ejercicios Keras/RL no son odontológicos. El05 tiene cuatro patologías y no dispone de last.pt según INFO.txt. Su código original referenciado estaba en `/home/javier/PROYECTO_FINAL/`, no recuperado en este Mac.

Mejor mAP95 de patología observado: `06_dental_gpu_v5_final-2/last.pt` (0,775698), mAP50=0,922375, precision=0,873563, recall=0,870229, F1=0,871893;228TP/33FP/34FN. Solo50panorámicas/262cajas públicas de entrenamiento potencialmente vistas. No Accuracy ni validación independiente. No da cuadrante. Disponible como primera opción «Modelo06last: patologías … sin cuadrantes»;05best conservado como alternativa. Los modelosFDI se mantienen separados y explícitamente identificados.

Corregida la tabla heredada: no se llama al estimador geométrico al presentar detecciones. Los códigosFDI17y43, si se usa una salidaFDI, se muestran comoQ1yQ4 sin pedir guías. El modelo solo de patologías deja el cuadrante sin asignar. Se invalidan estados antiguos por versión y se reinicia el servidor para descargar módulos Python de versiones anteriores.21pruebas dirigidas superadas, incluido el caso exacto comunicado por el usuario.

Sigue pendiente localizar el código/modelo original que producía caries por cuadrante sinFDI. No se fabricó esa capacidad ni se entrenó un sustituto. Los resultados actuales no acreditan el rendimiento clínico recordado. El original de pesos, datasets y evaluaciónRAG permanece intacto.

## Ajuste autorizado: cuadrantes directos (vigente)

El usuario autorizó explícitamente preparar y entrenar localmente un modelo de patología/cuadrante sinFDI el6/12/2026. Esto amplía la restricción anterior de reutilizar pesos. Se ajustó la arquitectura YOLOv8s desde06last, elegido por mayor mAP local de patología. Los originales permanecen intactos.

El ajuste terminó:23épocas por early stopping, checkpoint elegido de época15,20,2minutos de proceso de entrenamiento/finalval enMPS, batch1,640máximo lado y10capas de backbone congeladas. No se entrenó desde cero.16clases Q1–Q4 × cuatro patologías; se usan categorías de cuadrante y patología, sin numeración FDI.564imágenes de ajuste/141de validación; posible exposición de la base y10imágenes coincidentes con la selección previa. Sin validación clínica independiente.

Recorrido desplegado a confidence0,25/IoU0,50:precision conjunta80,36%,recall76,14%,F1=0,7819,mAP50=0,7962,mAP50:95=0,6249;536TP/131FP/168FNsobre704cajas. Cuadrante correcto528/544entre cajas emparejadas por patología/IoU, una fracción condicionada, NOAccuracyglobal. Q3caries/profunda tiene recall66,7%. El modelo base06detecta más patologías en la misma validación; el nuevo aporta cuadrantes directos, sin demostrar mejora clínica global.

Modelo: `training/quadrant_pathology/trained_model.json`; pesos: `training/quadrant_pathology/runs/quad16_mps_full_01/weights/best.pt`. Informe: `training/quadrant_pathology/TRAINING_REPORT.md`; métricas y CSV en esa carpeta. Scripts de preparación, ajuste, evaluación y reporte conservados;25pruebas dirigidas superadas, incluido modoUI sin columna FDI. Prueba funcional pública real:2cajas con cuadrantes3y4, sin guardar la imagen, sin groundtruth de validation.

Para probarlo:recargar http://127.0.0.1:8502/ → Vision → «Nuevo modelo:patología y cuadrante directo(experimental,sinFDI)» → Panorámica públicaDENTEX o imagen local → Analizar experimentalmente. Cajas coloreadas por score; no probabilidad clínica. No hay guías geométricas ni piezaFDI en esa opción.

La referenciaGitHub del usuario identifica otro modelo:YOLO11nNano, `weights/best_yolo11n_dental.pt`, copia idéntica publicada/local/01_modelo2_patologia. README:mAP50histórico82,30%, noAccuracy. Sus clases son cuatro patologías; FDI figura como trabajo pendiente. Identificación/hash y comprobación adicional de inferencia640en `evaluation/vision/original_repo_identification.json` y `original_nano_640_metrics.json`. No se reproducen las cifras históricas en las50panorámicas completas; no equivale al conjunto original ni invalida usos en recortes no evaluados.

## Generativo local opcional y consultas de ejemplo (vigente)

Autorización explícita del usuario: activar/desactivar un generador cuando quiera. Se añadió el interruptor «Activar generativo local (experimental)» en Knowledge, apagado por defecto. Su estado es por sesión. Activarlo no hace llamadas por sí solo: hay que pulsar «Buscar y generar borrador local» o «Generar borrador con estos fragmentos». Apagar cancela el proceso activo, descarta el borrador y evita nuevas llamadas. Navegar fuera de Knowledge cancela una tarea que siga en curso.

Backend único: qwen3:1.7b ya instalado en Ollama, HTTP hardcoded a127.0.0.1:11434, sin proxy ni redirects, sin descargas automáticas. Red del worker limitada por audit hook a ese puerto. No importsSDKcloud ni llamadasAWS. keep_alive=0libera el modelo tras la petición. Proceso independiente para que el interruptor siga disponible durante la generación; límite180segundos.

La recuperación conserva run_query(mode='retrieval',review_store=None). Los borradores son un canal experimental separado, clinical_release_allowed=False y semantic_support_verified=False. Se verifican formato e IDs de referencias, no el respaldo semántico de cada paráfrasis. El modelo puede omitir condiciones o introducir afirmaciones sin respaldo; no se ha validado clínicamente. GenerationGuard, ReviewStore, índices, métricas históricas y STOPde experimentos remotos no se modificaron. Esta función no reabre rondasBedrock ni promueve el generador clínico.

Comprobaciones:6consultas recuperan5fragmentos cada una;2borradores reales locales completados (caries profunda20,96s; terceros molares17,2s);cancelación real del proceso en0,004s. Un primer contrato de salida falló y se conserva en smoke_initial_schema_failure.json. Se simplificó el formato para que párrafos vacíos signifiquen abstención, sin rescatar aquella respuesta. Pruebas en tests/test_local_documentary_draft.py y logs platform/checkpoints/local_generation/.

Consulta «protocolo para diente impactado»: el clasificador actual no reconoce impactado y bloquea antes de buscar. Sin alterar el clasificador congelado, la UI explica el límite y ofrece precargar una consulta reconocida sobre terceros molares incluidos. No se convierte silenciosamente un diente genérico en un tercer molar.

Lista legible: `PREGUNTAS_DENTAL_AI.txt` y copia en `~/Documents/BBKDatacience/Preguntas_Dental_AI_Knowledge.txt`. También se descarga desde Knowledge → «Preguntas de ejemplo y documento para descargar». Lista técnica original: evaluation_dataset.py (diez casos con positivos, negativos y aclaración); no se abrió holdout. Corpus limitado a los documentos indexados; Vision no amplía automáticamente el vocabulario ni las fuentes de Knowledge.

Código nuevo: local_documentary_draft.py (contrato, elegibilidad, proceso/cancelación) y local_documentary_draft_worker.py (solo Ollama local). Las consultas y borradores interactivos no se guardan automáticamente; solo se archivaron los casos técnicos fijos de prueba.

## Recuperación de Ollama · 7 de diciembre de 2026

La consulta mostraba error_tecnico/RuntimeError porque no había servicio escuchando en127.0.0.1:11434. El frontend sí estaba abierto en8502. Se arrancó el Ollama ya instalado, restringido a loopback, y se confirmaron qwen3-embedding:0.6b y qwen3:1.7b. Dos consultas reales recuperan5fragmentos: «Protocolo caries profunda» y «Protocolo para terceros molares incluidos». No se invocó generación en estas comprobaciones.

`run_platform.sh` ahora ejecuta la comprobación `local_services.py` antes de abrir Streamlit: reutiliza un servidor sano, evita iniciar un duplicado si el puerto está ocupado y arranca `ollama serve` en segundo plano si falta. No descarga modelos ni instala servicios de inicio de sesión. Si falla, el frontend abre igualmente para conservar Vision independiente. Logs del servicio en `.runtime/services/ollama.log`.

Knowledge explica si el error se debe a Ollama detenido o embeddings ausentes y ofrece el botón «Iniciar Ollama local». Tras recuperarlo hay que volver a pulsar Buscar. El frontend que había arrancado el usuario no fue terminado; basta recargar para ver las mejoras. No se modificaron corpus/índices, guardas o métricas históricas.38pruebas dirigidas superadas; evidencia en platform/checkpoints/ollama_recovery_20261207.json y ollama_recovery_tests_20261207.log.


## Respuesta preparada 1: avulsión · 7 de diciembre de 2026

A petición del usuario, su texto adjunto se conserva íntegro en `prepared_answers/avulsion_permanente.txt` y se presenta como «Respuesta 1 · Protocolo de avulsión de diente permanente», antes de los fragmentos. «Protocolo avulsión» ofrece el botón «Ver respuesta 1: diente permanente»; una consulta explícita sobre diente permanente muestra el texto directamente. Las consultas sobre dientes temporales, personalizadas o fuera de las variantes exactas no activan esta respuesta. No depende del generativo ni de que Ollama responda.

Se distingue de la recuperación y de la generación en directo. Incluye observaciones editoriales separadas, con enlace a IADT 2020/AAPD, sobre pronóstico, valoración individual, antibióticos, tétanos, férula y seguimiento; no constituye una validación clínica. El resultado original de recuperación y sus guardas se conservan. Se actualizó la lista descargable de preguntas y su copia en BBKDatacience. Evidencia: `platform/checkpoints/prepared_avulsion_20261207.json`; pruebas dirigidas: `platform/checkpoints/prepared_avulsion_tests_20261207.log`.


## Respuesta preparada 2: caries profunda · 7 de diciembre de 2026

Se añadió el texto aportado en el chat como «Respuesta 2 · Protocolo de caries profunda», antes de los fragmentos. Se conserva en `prepared_answers/caries_profunda.txt`, con su formato Markdown, y se puede descargar desde Knowledge. Consultas exactas generales admitidas: «Protocolo caries profunda», «Protocolo de caries profunda» y «Protocolo para la caries profunda», entre otras variantes de artículos equivalentes. No sustituye respuestas a casos personalizados o consultas más específicas. La respuesta 1 de avulsión conserva su número y selección de diente permanente.

El texto se identifica como aportado por el usuario, pendiente de validación clínica y separado de la generación y la recuperación. Funciona con el generativo apagado y se muestra incluso cuando el recuperador devuelve error técnico. Sin cambios en el índice, las guardas, la recuperación original o Vision. Se actualizó la lista descargable y la copia en BBKDatacience. Evidencia: `platform/checkpoints/prepared_caries_20261207.json` y `platform/checkpoints/prepared_caries_tests_20261207.log`.


## Respuesta preparada 3: terceros molares incluidos · 7 de diciembre de 2026

El adjunto se conserva íntegro en `prepared_answers/terceros_molares_incluidos.txt` y se presenta como «Respuesta 3 · Protocolo para terceros molares incluidos», antes de los fragmentos, con descarga del texto original. Consultas admitidas: solicitudes generales exactas sobre protocolo de terceros molares incluidos o impactados; no se extiende a cualquier diente incluido ni a casos personalizados. Las respuestas 1 y 2 mantienen su numeración.

Disponible con el generativo apagado y aunque la recuperación devuelva error técnico. Se identifica como texto aportado, pendiente de validación clínica y separado de la generación y la recuperación. Incluye observaciones editoriales separadas sobre la atribución no verificada al consenso de 2026, CBCT y tratamiento de alveolitis; enlaces a SECIB 2023 y SDCEP. Se actualizó la lista descargable y la copia en BBKDatacience. Sin cambios en guardas, recuperación original, índices ni Vision. Evidencia: `platform/checkpoints/prepared_third_molar_20261207.json` y `platform/checkpoints/prepared_third_molar_tests_20261207.log`.


## Vigente: salida directa de los tres textos · 7 de diciembre de 2026

Por instrucción expresa del usuario, «protocolo de avulsión», «protocolo caries profunda» y «protocolo para terceros molares» devuelven directamente sus textos íntegros, conservando números 1, 2 y 3. Se eliminaron del resultado las observaciones editoriales, los comentarios, las confirmaciones y los diagnósticos del recuperador. Esta instrucción sustituye la presentación descrita en los apartados anteriores de respuestas preparadas.

La selección de texto guardado se resuelve antes de llamar a recuperación o generación. Tiene prioridad incluso con el generativo activado, no depende de Ollama y cancela cualquier borrador anterior. Los textos originales no se modificaron. Se mantiene la procedencia interna `user_supplied_text` y `generation_allowed=False`, sin presentarlo como resultado del modelo ni modificar GenerationGuard. Las consultas distintas o personalizadas siguen el circuito original; los ejemplos archivados siguen identificándose como archivados. No se modificaron Vision, corpus, índices o métricas históricas. Se actualizó la lista de preguntas y su copia en BBKDatacience. Evidencia: `platform/checkpoints/prepared_direct_20261207.json` y `platform/checkpoints/prepared_direct_tests_20261207.log`.


## Recuperación de importación en sesión abierta · 7 de diciembre de 2026

Se recibió un ImportError al importar prepared_answer_for desde el proceso Streamlit abierto, aunque el archivo actual y una importación Python nueva contenían la función. La UI usa ahora get_prepared_answer en los dos puntos de acceso; si el módulo conserva una API anterior sin el resolver, invalida las cachés de importación y recarga ese módulo antes de resolver la consulta. No se reinició ni terminó el servidor del usuario.

Se reprodujo la ausencia del resolver en el módulo cacheado mediante una prueba de regresión: recupera las tres respuestas sin llamar a recuperación o generación.45pruebas dirigidas superadas. También se recargó el navegador existente y se verificaron las tres consultas en la aplicación real, con respuestas 1, 2 y 3 y sin el error de importación. Los textos y las guardas no cambiaron. Evidencia: `platform/checkpoints/prepared_import_recovery_20261207.json` y `platform/checkpoints/prepared_import_recovery_tests_20261207.log`.


## Respuesta directa 4: absceso periapical · 7 de diciembre de 2026

Se añadió el texto aportado como respuesta 4 para «protocolo absceso periapical», «protocolo de absceso periapical» y «protocolo para el absceso periapical». Se conserva en prepared_answers/absceso_periapical.txt; se normalizaron únicamente los escapes de salto de línea y numeración del mensaje. Se muestra directamente sin análisis ni comentarios, con prioridad sobre recuperación y generación incluso cuando esta está activada. No sustituye consultas personalizadas o más específicas. Las respuestas 1–3 no cambian.

Se versionó el módulo de respuestas para que una sesión Streamlit con el resolver anterior lo recargue y reconozca la nueva respuesta, evitando repetir el problema de caché. Se añadió una prueba de esa actualización y se amplió la prueba de salida directa a las cuatro respuestas, con generativo encendido y apagado. Lista descargable y copia BBKDatacience actualizadas. Sin cambios en guardas, corpus, índices, métricas o Vision. Evidencia: platform/checkpoints/prepared_abscess_20261207.json y prepared_abscess_tests_20261207.log.


## Gráfica ROC de decisiones binarias · 8 de diciembre de 2026

Se generó una gráfica solicitada por el usuario a partir de la matriz histórica final12_retrieved de Haiku 4.5: TP8, FN1, FP0, TN3. El punto observado es FPR0/TPR0,8889. El área trapezoidal al tratar las decisiones como score binario es0,944444 (igual a balanced accuracy); se identifica explícitamente como AUC de decisiones binarias, no como ROC de puntuaciones continuas ni como calidad clínica de las respuestas. No hay un barrido de umbrales sobre confidencias.

Artefactos en evaluation/roc_binary_decision_20261208/: PNG/SVG revisados visualmente, build_roc.py y roc_binary_metrics.json con procedencia y hash. Solo doce consultas y referencias provisionales IA. Se conservó sin cambios evaluation_metrics.json; su ROC_AUC_sufficiency continua sigue no disponible. No se hicieron inferencias nuevas ni se abrió holdout.
