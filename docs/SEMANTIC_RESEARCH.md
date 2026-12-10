# Investigación semántica local · 5 de diciembre de 2026

## Qué se intenta medir

Relevancia indica relación con la consulta. Entailment relaciona una premisa con una
**afirmación declarativa**, no demuestra que un fragmento responda una pregunta abierta.
Suficiencia exige cubrir todos los componentes solicitados y conservar condiciones y
excepciones. Compatibilidad clínica es otra dimensión: población, dentición, lesión,
madurez y fuente. Ninguna puntuación aislada sustituye las otras dimensiones.

## Alternativas actuales revisadas

Los tamaños de artefactos y revisiones se consultaron mediante la API pública del Hub;
quedan registrados en `data/experimentos/semantic_20261205/model_research_metadata.json`.
La memoria estimada previa no se trata como una medición. La latencia depende del Mac,
longitud, runtime y concurrencia; las cifras de benchmarks publicados no se trasladan al M1.

| Alternativa | Pesos observados / idiomas / licencia declarada | Memoria y latencia | Adecuación y decisión |
|---|---|---|---|
| MiniLMv2-L6 NLI | 106.995.589 parámetros; ONNX FP32 428,13 MB + tokenizer 17,08 MB; entrenamiento MNLI/XNLI, incluye ES/EN; MIT | Medido: procesos ~516–614 MiB de RSS máximo según tarea; CPU, dos hilos. Latencias individuales en informes | Entailment/contradicción y zero-shot. Seleccionado, posteriormente rechazado para autorización |
| mMARCO mMiniLMv2-L12 reranker | 117.641.603 parámetros; FP32 470,59 MB; ONNX int8 ARM64 118,62 MB; 15 idiomas, Apache-2.0 | No descargado ni medido; int8 reduce pesos, no garantiza el mismo ahorro en RSS | Relevancia query-passage; no acredita suficiencia. No seleccionado para evitar otro ciclo de retrieval |
| mDeBERTa-v3-base MNLI/XNLI | 278.812.163 parámetros; safetensors FP16 557,65 MB; ONNX quantizado 338,68 MB; MIT declarada | No descargado ni medido; reserva mayor y arquitectura más costosa que MiniLM | Alternativa NLI de mayor capacidad; fuera del máximo de dos modelos locales |
| Qwen3 pequeño ya instalado en Ollama | Tag local qwen3:1.7b; artefacto 1,359 GB, Q4_K_M según inventario; familia multilingüe, Apache-2.0 en model card | Juez medido: p50 ~1,884 s, p95 ~4,390 s. Memoria del servidor se registra separada del proceso Python | Puede juzgar cobertura y extraer entidades, pero puede sobreafirmar suficiencia. Segundo seleccionado, solo evaluación/extracción |
| LLM remoto | Depende de proveedor/modelo y autorización | Sin evaluación ni llamadas de pago | No seleccionado en esta fase |
| Híbrido | Reutiliza el juez local y vetos de compatibilidad/tablas existentes | Sin tercer modelo; latencia del juez y coste marginal del veto | Ablation justificada para separar suficiencia de integridad; insuficiente para autorizar generación |

Fuentes primarias: [MiniLM NLI](https://huggingface.co/MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli),
[mMARCO reranker](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1),
[mDeBERTa NLI](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli),
[Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B).
La ficha NLI declara capacidad multilingüe amplia; eso no demuestra calidad clínica en español.
Las licencias indicadas son las declaradas en las fichas; no acreditan derechos sobre el corpus dental.

Los [Cross-Encoders oficiales](https://www.sbert.net/docs/cross_encoder/pretrained_models.html)
distinguen modelos de ranking, QNLI, NLI y similitud. Un reranker entrenado en relevancia no
se convierte en detector de suficiencia por aplicar sigmoid o un umbral.

## Diseño fijado antes de inferir

Máximo dos modelos: MiniLM NLI en ONNX CPU y Qwen ya instalado. No se descargó Qwen ni
un reranker adicional. El NLI usa una revisión de commit fija, sin ejecutar código remoto.
El juez solo devuelve una categoría JSON, con temperatura 0, seed 42, contexto 2048,
96 tokens máximos y `think=false`; la extracción de consultas usa un contrato separado
con 256 tokens máximos. [API estructurada Ollama](https://github.com/ollama/ollama/blob/main/docs/api.md),
[control de thinking](https://github.com/ollama/ollama/blob/main/docs/capabilities/thinking.mdx).

A/B reutilizan predicciones archivadas. C ejecuta una vez el juez sobre 150 pares de
desarrollo. D reutiliza C y veta positivos con evidencia excluida o integridad tabular
no demostrada. No hay búsqueda de prompts ni umbrales sobre el holdout. Los errores se
conservan. Los scores NLI no están calibrados como probabilidades clínicas.

## Resultados y decisiones

C emite 82 sufficient, 61 falsos positivos provisionales: precision 25,61%, recall global
41,18%, F1 31,58%. D reduce a 37 sufficient, 16 falsos positivos: precision 56,76%,
recall 41,18%, F1 47,73%. Ambos son inadecuados para autorización. Cobertura de decisión
(no unknown): C 100%, D 70%; cobertura no equivale a calidad. Los estados partial se
consideran decisiones negativas para el binario sufficient y no respuestas autorizadas.

NLI: 14/20 relaciones sintéticas correctas, 6/9 contradicciones detectadas; la auditoría
acepta 6/8 paráfrasis respaldadas y una contradicción. La contradicción «cerrado» frente a
«abre» es un fallo real conservado. No se reemplaza por una regla posterior para ocultarlo.

Query understanding NLI: 5/24 acuerdos temáticos frente a 16/24 del baseline;
0/6 fuentes nuevas. Se conserva como variante rechazada, sin promover a la aplicación.
El extractor Qwen se evalúa separadamente con el mismo conjunto nuevo de desarrollo.

Los resultados usan etiquetas provisionales IA y ejemplos sintéticos. No acreditan
validez clínica, independencia estadística ni generalización. La pequeña prueba de
relaciones sí permite medir contradicciones textuales sintéticas; el challenge carece
de esa etiqueta y allí se informa como no evaluable.

## Reproducción

Instalar `requirements-semantic.lock.txt` en un venv separado. Ejecutar
`python prepare_semantic_model.py --download` para el único modelo nuevo (~445 MB),
o suministrar la caché preparada. Arrancar Ollama con el tag ya instalado. Los scripts
crean informes con modo exclusivo y checkpoints; usar una carpeta nueva para una réplica.
Se conservan hashes de datos, módulos, modelo y prompts, y el código exacto del primer
juez en `frozen_code/semantic_evaluators_judge_v1.py`.

La medición de memoria distingue RSS Python y metadatos de modelos cargados en Ollama.
Hubo procesos locales concurrentes durante parte de la evaluación: latencias son
observaciones de esta sesión, no un benchmark aislado ni cifras garantizadas.

Resultado final de extracción Qwen: 15/24 acuerdos temáticos aislado, 19/24 completando solo
ausencias del baseline; fuentes 5/6 nuevas y 15/15 solicitudes históricas AAPD. También
inventa una organización en un smoke operativo. Su salida de fuente debe anclarse en la
consulta; se conserva el error previo. Opción de UI apagada por defecto, sin autorización.
