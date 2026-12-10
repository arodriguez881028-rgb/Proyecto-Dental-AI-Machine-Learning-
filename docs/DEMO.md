# Dental AI — demostración local integrada

6 diciembre 2026. Defensa del jueves 10 de diciembre, aproximadamente 15 minutos. Plataforma educativa y experimental, sin validación clínica. Knowledge y Vision son pipelines independientes.

## Arranque

```zsh
cd .
./run_platform.sh
```

Abrir http://127.0.0.1:8502 . El comando utiliza el venv RAG existente y escucha únicamente en loopback. `app.py` permanece como interfaz documental anterior, intacta. La entrada integrada es `platform_app.py`.

## Knowledge

1. Abrir **Dental AI Knowledge**.
2. Consultar **Protocolo caries profunda** y pulsar Buscar evidencias.
3. Mostrar los cinco fragmentos del índice real, documento/página, texto original, procedencia y puntuaciones disponibles.
4. Explicar que recuperar un fragmento no lo convierte en una respuesta clínica verificada. La generación sigue desactivada.
5. Consultar **Protocolo de avulsión dental** para mostrar la necesidad de aclaración de dentición.

Se necesita Ollama local y `qwen3-embedding:0.6b` para embeddings. No se descargan modelos automáticamente. El frontend fuerza loopback y `mode='retrieval'`, sin ReviewStore ni camino de generación remota.

Si Ollama no está disponible, pulsar **Ver ejemplo documental offline archivado**. El aviso de reproducción permanece visible. No llamar búsqueda en directo a un resultado archivado.

## Vision

Modelo principal para caries y cuadrante: `20_yolo_dentex_fdi_patologia-4`, con97clases conjuntas pieza/patología. Elegir «Modelo20: piezaFDI y patología conjuntamente». Las otras opciones resuelven tareas distintas y conservan sus salidas separadas.

1. Abrir **Dental AI Vision**.
2. Elegir **Panorámica pública DENTEX**. Se lee una imagen del ZIP local auditado, con atribución CC BY 4.0, sin extraer ni copiar la radiografía.
3. Mantener el umbral 0,25 y pulsar **Analizar experimentalmente**.
4. Mostrar las cajas y scores realmente emitidos, el dispositivo CPU, carga y tiempo de inferencia. No interpretar scores como probabilidades clínicas ni emitir diagnósticos o tratamientos.
5. Como control adicional, **Control técnico sintético** muestra una imagen geométrica no radiográfica. El detector también emitió detecciones allí: ese contraejemplo se conserva y no se presenta como tasa clínica de errores.

También se admiten PNG/JPEG locales desidentificados ≤10 MB, ≤16 MP y ≥32×32. El selector exige panorámica completa para el candidato actual; no demuestra automáticamente que el archivo corresponda a ella. Los archivos subidos y las anotaciones se mantienen en memoria y no se guardan automáticamente. El worker carga un modelo bajo demanda, termina al devolver el resultado y bloquea conexiones de red.

El worker usa `.runtime/vision_env/bin/python`. El entorno viejo del proyecto YOLO estaba roto y no se modificó. Los pesos originales se verifican por SHA-256 y se cargan mediante `torch.load(weights_only=True)` con globals inspeccionados y allowlist explícita.

## Dashboard y arquitectura

- Knowledge: escoger dataset antes de interpretar una métrica. Mostrar denominadores, tipo de referencia y NA. Oracle/Retrieved: esquema 12/12 en ambos, contrato 4/12 y 6/12, positivos utilizables 0/8 y 1/9.
- Vision: seleccionar tarea; las 32 clases FDI no se comparan como patología de cuatro clases. Los resultados del entrenamiento, checkpoint y última época son históricos. Una evaluación sobre entrenamiento público potencialmente visto es exploratoria, nunca un test independiente.
- Arquitectura: interfaz común, índices y modelos separados. El dashboard lee artefactos, sin recalcular modelos al abrirse.

## Alternativa offline

`presentation/offline_demo.html` muestra capturas y resultados archivados sin servidor ni inferencia. La presentación editable y sus PNG también funcionan sin red. La demo pública Vision precisa que `validation_data.zip` siga en su ruta auditada; si se mueve, volver a auditar su nueva ubicación antes de usarla.

## Verificación y límites

Las pruebas nuevas cubren navegación sin inferencias, modo extractivo forzado, errores de imagen, modelos ausentes, independencia de módulos y aritmética de matching/AP. El arranque, la navegación real en navegador y la inferencia CPU se verifican por separado. El número histórico de 166 tests no se convierte en un nuevo recuento de suite completa.

No se toca holdout, pesos, corpus/índices, Generation Guard ni ReviewStore. No nuevas inferencias remotas, AWS, credenciales, commits o publicación. Ver `platform/checkpoints/final_verification.json` para integridad y alcance real de las comprobaciones.

## Actualización tras completar training_data.zip

Auditoría: 705 imágenes/3.529 anotaciones de diagnóstico. Comparación exploratoria: 12 entrenamientos, 11 configuraciones únicas sobre 50 imágenes / 262 cajas (sin test independiente). Selección actual: modelo 05 YOLOv8s: mAP50=0,9135,mAP50:95=0,7672,TP228/FP34/FN34,precision=recall=F1=0,8702. Empata con 06 porque el checkpoint es idéntico. Input 640, 11.137.148 parámetros, 85,35 MiB. Mediana CPU 69,49 ms/imagen, N=50; pico RSS worker 542,64 MiB, excluye resto del equipo. No confundir con el arranque completo: prueba funcional pública N=1 tardó 6,82 s, incluida importación/carga.

Las cifras 0,823 y 0,89081 del Nano pertenecen a registros históricos de otro candidato, no a la evaluación actual. Su resultado de 0 matches sobre panorámicas/input 224 no demuestra calidad en recortes. Se conservan sin ocultarlos. Las referencias públicas de training pudieron verse al entrenar: no afirmamos validación clínica ni superioridad independiente. Evaluación independiente sigue pendiente.

Material vigente: `presentation/Dental_AI_Defensa_2026-12-10_v2.pptx` y `presentation/PRESENTATION_SCRIPT.md`. No es necesario extraer training_data.zip; conservar el original en Downloads.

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
