# Dental AI — preguntas para la defensa

**¿Es un sistema clínicamente validado?** No. Es un prototipo educativo que integra búsqueda documental e inferencia experimental. Ni integración ni confidence implican eficacia diagnóstica.

**¿Por qué hay dos módulos?** NLP/Information Retrieval resuelve búsqueda y trazabilidad textual. Computer Vision detecta regiones y clases en imágenes. Comparten la interfaz, no pesos, datasets o referencias.

**¿El RAG genera respuestas?** El recorrido operativo es extractivo. La evaluación documental final obtiene esquema válido en 24/24 salidas históricas pero solo 0/8 y 1/9 positivos utilizables bajo contenido y contrato. La decisión generativa sigue en NO-GO.

**¿Cuál es la precisión del sistema?** No hay una precisión clínica global. Cada tarea tiene su referencia y denominador. La precisión de decidir responder no es precisión de contenido clínico; mAP tampoco es Accuracy.

**¿Qué demuestra Hit@3 8/8?** Encontrar al menos un segmento de referencia en las primeras tres posiciones de los ocho positivos originales del tramo final. No generaliza al corpus completo ni prueba suficiencia de toda consulta.

**¿Qué demuestra una cita válida?** Que el identificador se resuelve y el texto literal corresponde según la métrica técnica. No demuestra pertinencia, entailment o preservación de condiciones. Oracle tiene 0/19 y Retrieved 12/25 citas exactas y resolubles.

**¿Por qué el microbenchmark Haiku funciona y el documental no?** Cambian dataset, complejidad y contrato. Seis reglas ficticias con formato correcto no acreditan calidad documental o clínica. Strict Tool además contesta un negativo de otra fuente.

**¿Por qué YOLOv8s modelo 05?** Obtuvo el mayor mAP@50:95 exploratorio (0,7672) sobre las mismas 50 panorámicas y 262 referencias, con F1=0,8702. El 06 empata porque sus pesos son idénticos. Carga CPU viable: pico worker 542,64 MiB. Selección provisional: training público potencialmente visto, sin ganador independiente. El Nano fue el candidato técnico inicial y su selección queda preservada.

**¿Qué hacen los otros modelos?** Se auditaron 20 entrenamientos: 12 de patología de cuatro clases, seis FDI de 32, uno de morfología de cuatro y uno combinado FDI/patología de 97. Se mantienen separados.

**¿Por qué aparecen 0,823 y 0,89081 de mAP50 para el mismo candidato?** Son registros distintos: última época del CSV frente a valores guardados en el checkpoint. No se sustituye uno por otro ni se llama a esas cifras evaluación independiente. La cercanía inusual entre mAP50 y mAP50:95 necesita el evaluador original para validarse.

**¿Qué dataset se ha recuperado?** Training público DENTEX completo: 705 panorámicas de diagnóstico y 3.529 cajas. Se auditaron corrupción, dimensiones y duplicados exactos. También validation pública: 51 archivos y 50 imágenes únicas, sin anotaciones. Las particiones originales y los pacientes de entrenamiento no están disponibles; descargar training no garantiza independencia.

**¿Se puede evaluar con entrenamiento público?** Sí, como concordancia exploratoria sobre datos potencialmente vistos, con esa limitación explícita. No sirve para demostrar generalización ni elegir un ganador validado. Debe fijarse la muestra y el protocolo antes de mirar nuevas predicciones.

**¿Por qué no ROC-AUC, Specificity o MCC para el detector?** Requieren una unidad positiva/negativa y negativos definidos. Los scores de cajas no son probabilidades por paciente y el fondo no aporta TN clínicos válidos. Para detección se usan AP/mAP, precision/recall/F1 con matching IoU y conteos de objetos.

**¿Qué significa una caja en el control sintético?** Una salida real del detector ante una entrada fuera de dominio. Es un contraejemplo a interpretar confidence como certeza clínica. No se transforma en una tasa poblacional de falsos positivos.

**¿Se generan mapas de calor o máscaras?** No. El candidato devuelve bounding boxes. No se inventan ROI, máscaras, Grad-CAM ni recomendaciones terapéuticas.

**¿Cómo se conserva privacidad?** Imágenes en memoria, proceso local, sin guardado automático de uploads y con conexiones de red del worker bloqueadas. Las capturas y materiales compartidos no incluyen radiografías o datos identificativos.

**¿Por qué dos entornos?** El venv documental permanece estable. El entorno YOLO previo estaba roto; Vision usa uno aislado para evitar conflictos y cargar PyTorch solo cuando se analiza. Un fallo de Vision no impide Knowledge y Ollama no es requisito de Vision.

**¿Qué se ha medido de memoria?** RSS del proceso worker en la ejecución registrada. No es memoria total del equipo, del modelo, del sistema u Ollama. La comparación secuencial tiene N=50 por configuración: mediana, media y p95 disponibles. Para el modelo05 el pico RSS fue 542,64 MiB. No se midió memoria total, concurrencia ni MPS.

**¿Cómo se evita deserialización arbitraria?** Inspección estática del pickle, hash, clases exactas de framework en allowlist y `weights_only=True`. No se ejecutan notebooks desconocidos ni se usa `weights_only=False`.

**¿Qué falta para uso clínico?** Procedencia y particiones auditables, evaluación externa por paciente, referencias apropiadas, análisis de errores y calibración cuando corresponda, revisión experta independiente y requisitos de gobernanza aplicables. No se promete resolverlo dentro de esta demo.

## Actualización tras completar training_data.zip

Auditoría: 705 imágenes/3.529 anotaciones de diagnóstico. Comparación exploratoria: 12 entrenamientos, 11 configuraciones únicas sobre 50 imágenes / 262 cajas (sin test independiente). Selección actual: modelo 05 YOLOv8s: mAP50=0,9135,mAP50:95=0,7672,TP228/FP34/FN34,precision=recall=F1=0,8702. Empata con 06 porque el checkpoint es idéntico. Input 640, 11.137.148 parámetros, 85,35 MiB. Mediana CPU 69,49 ms/imagen, N=50; pico RSS worker 542,64 MiB, excluye resto del equipo. No confundir con el arranque completo: prueba funcional pública N=1 tardó 6,82 s, incluida importación/carga.

Las cifras 0,823 y 0,89081 del Nano pertenecen a registros históricos de otro candidato, no a la evaluación actual. Su resultado de 0 matches sobre panorámicas/input 224 no demuestra calidad en recortes. Se conservan sin ocultarlos. Las referencias públicas de training pudieron verse al entrenar: no afirmamos validación clínica ni superioridad independiente. Evaluación independiente sigue pendiente.

**¿El modelo original del GitHub ya daba cuadrantes?** El archivo publicado es YOLO11nNano de cuatro patologías; no contiene clases de cuadrante. La integraciónFDIfigura como pendiente. El modelo de cuadrantes directos es un ajuste nuevo autorizado, con16clases.

**¿El nuevo mejora el diagnóstico del modelo base?** No en la validación común realizada: añade cuadrantes, pero reduce el rendimiento de patología. Es un prototipo experimental con cifras y limitaciones explícitas. El acierto de cuadrante528/544está condicionado a matching de patología/IoU; no es Accuracygeneral y excluye omisiones/FP.

**¿Puede activarse un generador?** Sí, el usuario autorizó un borrador local opcional con qwen3:1.7b. Se activa/desactiva por interruptor y requiere una acción de búsqueda/generación. No equivale a habilitar respuestas clínicas verificadas. Referencias resueltas no acreditan fidelidad semántica. El apagado cancela el proceso activo y no se usan servicios de pago.

**¿Por qué no busca «diente impactado»?** El clasificador congelado carece de ese término. La UI lo explica y propone una consulta reconocida sobre terceros molares incluidos, sin extrapolar esa guía a todos los dientes impactados. Hay un documento de ejemplos descargable en la aplicación.
