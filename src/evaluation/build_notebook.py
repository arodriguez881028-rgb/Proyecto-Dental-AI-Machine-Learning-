"""Build and execute the offline evaluation notebook using this interpreter."""
from pathlib import Path
import json, os, sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpec

HERE=Path(__file__).resolve().parent
cells=[]
def md(s):cells.append(nbformat.v4.new_markdown_cell(s))
def code(s):cells.append(nbformat.v4.new_code_cell(s))
md('''# Dental AI — evaluación integral de modelos y sistema RAG

**1. Introducción y objetivos**

Corte: 6 de diciembre de 2026. Reanálisis cuantitativo de artefactos congelados, sin nuevas inferencias locales/remotas, sin AWS y sin abrir el holdout protegido. Objetivo: distinguir recuperación, suficiencia, estado de respuesta, estructura, contenido y citas. No hay una métrica clínica global demostrada.

El notebook genera los CSV/JSON, el informe y figuras PNG de 300 dpi y SVG. No importa módulos operativos del proyecto ni modifica respuestas, referencias, corpus, índices, guardas o ReviewStore.''')
code('''from pathlib import Path
import sys, json, hashlib, socket
import pandas as pd
from IPython.display import display, Markdown, Image

# Ejecutable desde el directorio raíz o desde evaluation/. No depende de una ruta de usuario.
candidates = [Path.cwd(), Path.cwd().parent]
ROOT = next(p for p in candidates if (p / 'evaluation' / 'offline_evaluation.py').exists())
sys.path.insert(0, str(ROOT / 'evaluation'))
from offline_evaluation import Evaluation, FINAL, MICRO, HUMAN, IDS
from metric_definitions import DEFINITIONS

# Bloqueo de conexiones Python salientes durante los cálculos.
# Los canales ZMQ ya establecidos del kernel no son inferencias ni conexiones del análisis.
network_attempts = []
def offline_network_guard(event, args):
    if event == 'socket.connect':
        network_attempts.append(str(args[1]))
        raise RuntimeError('Evaluación offline: conexiones de red prohibidas')
sys.addaudithook(offline_network_guard)
print('Raíz:', ROOT)
print('Evaluación offline; llamadas nuevas permitidas: 0')''')
md('''## 2. Metodología

Se conserva la unidad, referencia, numerador, denominador y cobertura de cada métrica. No se combinan datasets incompatibles ni snapshots como réplicas independientes.

La clase positiva de **suficiencia** significa evidencia suficiente. `unknown` y `clarification` quedan fuera de matrices selectivas y se contabilizan aparte. La clasificación interna no equivale a permiso de generar. La detección histórica de incompatibilidad tiene otra clase positiva explícita.

Para proporciones binarias se usan IC95% Wilson descriptivos. No se aplica Wilson a F1/MCC, medias por consulta o AUC. Preguntas/documentos compartidos implican dependencia: no se interpretan los IC como validación clínica. Las comparaciones de condiciones compartidas usan pares de preguntas; no significación no acredita equivalencia.

El JSON exportado usa `null` y los CSV `NA` para métricas desconocidas o indefinidas, nunca cero imputado.''')
code('''print('Definiciones explícitas disponibles:', len(DEFINITIONS))
display(pd.DataFrame([{'métrica': k, 'definición': DEFINITIONS[k]} for k in ['precision','recall_sensitivity','F1','F2','accuracy','specificity','MCC','decision_coverage','correct_abstention_rate','usable_positive_rate']]))''')
md('''## 3. Carga de artefactos

El lector solo admite rutas de `data/`, registra SHA-256 y rechaza rutas con `holdout`, `protected` o `lockbox`. No descubre contenido protegido ni lee `.env`. Se usan directorios finales, sin duplicar backups o versiones superseded. El manifiesto de entrada enumera exactamente los archivos utilizados.''')
code('''evaluation = Evaluation()
final_summary = evaluation.read(FINAL + 'tramo2_results_summary.json')
micro_summary = evaluation.read(MICRO + 'micro_results_summary.json')
id_summary = evaluation.read(IDS + 'results_summary.json')
print('Artefactos principales cargados, todavía sin cálculos de inferencia.')''')
md('''## 4. Exploración de datos

El experimento final contiene 12 preguntas en dos contextos, no 24 preguntas independientes. El microbenchmark contiene seis reglas ficticias en cuatro modalidades, no 24 reglas independientes. IDs restringidos se interrumpió tras un caso; cinco no ejecutados no cuentan como fallos.''')
code('''display(pd.DataFrame([
    {'dataset': 'Oracle vs Retrieved', 'preguntas': 12, 'intentos_observados': final_summary['requests'], 'respuestas': final_summary['responses'], 'no_ejecutados': len(final_summary['not_executed'])},
    {'dataset': 'Micro estructural', 'preguntas': 6, 'intentos_observados': micro_summary['new_attempts'], 'respuestas': micro_summary['provider_responses'], 'no_ejecutados': 0},
    {'dataset': 'IDs restringidos', 'preguntas': id_summary['planned_cases'], 'intentos_observados': id_summary['requests_attempted'], 'respuestas': id_summary['responses_obtained'], 'no_ejecutados': len(id_summary['not_executed'])},
]))''')
md('''## 5. Calidad de referencias

- **Sintéticas IA:** reglas ficticias del piloto/microbenchmark y pares NLI. Sin significado clínico validado.
- **Provisionales IA documentales:** challenge, P2, final Oracle/Retrieved e IDs. Los juicios de contenido son inspecciones IA históricas, no revisiones humanas.
- **Humanas:** primer pase de suficiencia de 13 contextos, un revisor; no revisión semántica de las salidas generadas. Nova archivado solo cubre tres positivos compatibles.
- **Páginas históricas:** referencias preliminares no exhaustivas, sin adjudicación clínica humana acreditada.

E12 cambia de respondibilidad entre Oracle y Retrieved. E02 tiene una referencia de completitud más extensa que la redacción literal de la pregunta; se mantiene y declara esta limitación.''')
code('''human_sufficiency = evaluation.read(HUMAN + 'sufficiency_evaluation.json')
reference_rows = []
for model, group in human_sufficiency['methods'].items():
    rs = group['cases']
    reference_rows.append({'método': model, 'predicciones_disponibles': len(rs), 'planificados': 13,
                           'positivos_evaluados': sum(r['expected_sufficient'] for r in rs if r['reference_binary_eligible']),
                           'negativos_evaluados': sum(not r['expected_sufficient'] for r in rs if r['reference_binary_eligible'])})
display(pd.DataFrame(reference_rows))
print('Revisiones humanas de respuestas generadas: 0 según artefactos históricos.')''')
md('''## 6. Matrices de confusión

TP/TN/FP/FN de suficiencia se calculan solo para decisiones explícitas con etiqueta comparable. Cobertura=decisiones/observados; unknown se muestra fuera de las celdas. La disponibilidad de predicciones se distingue de la cobertura entre predicciones observadas. Las matrices históricas de incompatibilidad conservan esa clase positiva; no son matrices de suficiencia.''')
code('''evaluation.audit_classification()
display(pd.DataFrame(evaluation.matrices))''')
md('''## 7. Precision, Recall, F1 y Accuracy

Precision=TP/(TP+FP); Recall=TP/(TP+FN); F1=2TP/(2TP+FP+FN); Accuracy=(TP+TN)/N decidido. Un clasificador que siempre devuelve unknown no tiene accuracy selectiva evaluable.

Se incluyen Specificity, F2, Balanced Accuracy, MCC, FPR, FNR y NPV. `classification_reports.json` usa scikit-learn y conserva indefinidos. Comprensión de consultas es multietiqueta: se calculan macro/micro/weighted por tema y se separa el acuerdo histórico por pertenencia de la coincidencia exacta de todo el conjunto.

Solo el NLI sintético conserva scores continuos adecuados para ROC/AUC y Precision–Recall; no se usan etiquetas binarias como probabilidades de suficiencia.''')
code('''evaluation.queries_and_nli()
metrics = pd.DataFrame(evaluation.metrics)
display(metrics[(metrics.dataset == 'challenge150_suficiencia') & metrics.metric.isin(['precision','recall_sensitivity','F1','accuracy','decision_coverage','global_positive_recall_with_unknown_abstention'])][['dataset','model','metric','value','numerator','denominator','excluded']])
display(metrics[metrics.family == 'query'][['dataset','model','metric','value','numerator','denominator']])''')
md('''## 8. Evaluación de recuperación

Precision@K cuenta unidades de referencia distintas entre K posiciones, Recall@K divide por las unidades anotadas, Hit@K indica al menos una coincidencia. MAP@K usa total de referencias anotadas por pregunta; MRR se trunca al ranking guardado. nDCG usa relevancia **binaria** y descuento log2(rango+1).

No anotado=sin crédito, no prueba de irrelevancia. Una página solo aporta crédito una vez. Se distinguen página, documento y segmento; no se infiere relevancia de chunks a partir de páginas. En el benchmark anterior solo se guardaron cinco resultados: @10 queda NA.

El final conserva listas de candidatos completas: FTS5/vector se reconstruyen de sus rangos, RRF de rangos con k=60, y reranking del orden congelado. El orden por score híbrido es un diagnóstico retrospectivo. No hay nuevas búsquedas, embeddings o inferencias. No hay medición de latencias individuales de FTS5/embeddings/RRF a partir de estos datos.''')
code('''evaluation.retrieval()
evaluation.historical_summaries()
metrics = pd.DataFrame(evaluation.metrics)
display(metrics[(metrics.family == 'retrieval') & metrics.metric.isin(['hit_rate@3','MRR@10','precision@5','recall@5','nDCG@5','selected_segment_recall','component_availability'])][['dataset','model','metric','value','numerator','denominator']])''')
md('''## 9. Evaluación generativa

Esquema, contrato, contenido y citas son dimensiones distintas. Se evalúan por separado Qwen3:1.7B, Nova 2 Lite y modalidades Haiku nativa/Tool/Strict Tool en sus datasets originales.

Faithfulness, relevancia, completitud, condiciones y negaciones se recalculan solo donde hay juicios IA archivados con la unidad pertinente. Los juicios humanos permanecen ausentes. Una cita exacta no acredita respaldo semántico. En IDs se examina el parseo crudo sin reparar la proyección rechazada ni atribuir al modelo texto que añadiría el backend.''')
code('''evaluation.generation()
metrics = pd.DataFrame(evaluation.metrics)
display(metrics[(metrics.family == 'generation') & metrics.metric.isin(['schema_compliance','contract_compliance','positive_complete_grounded','usable_positive_rate','claim_faithfulness','answer_completeness','unsupported_claim_rate'])][['dataset','model','metric','value','numerator','denominator','reference_type']])''')
md('''## 10. Evaluación de abstenciones

Correct abstention=negativos bloqueados/negativos; incorrect abstention=positivos bloqueados/positivos. Abstention precision=TN/(TN+FN), recall=TN/(TN+FP). Una abstención correcta no es una respuesta positiva útil.

Se distribuyen los cinco tipos solicitados y se añade una categoría explícita sin juicio cuando falta evaluación del contenido. `correcta` en esta distribución significa contenido completo/fundamentado bajo inspección IA, sin exigir contrato; la utilidad con contrato se informa aparte. Selective accuracy de contenido no se calcula si faltan juicios de respuestas emitidas.''')
code('''display(pd.DataFrame(evaluation.abstentions))
display(pd.DataFrame(evaluation.metrics).query("family == 'abstention' and dataset.str.startswith('final12')")[['dataset','metric','value','numerator','denominator']])''')
md('''## 11. Oracle Context vs Retrieved Context

Valores congelados contrastados con resultados por solicitud y juicios originales: esquema 12/12 en ambas condiciones, contratos 4/12 y 6/12, contenido completo en ocho positivos originales 6/8 en ambas, positivos utilizables 0/8 y 1/9. Las citas de respuestas suman 19 y 25; exactas/resolubles 0 y 12.

Retrieved tiene nueve contextos respondibles porque E12 contiene evidencia adicional. La comparación emparejada de contenido se restringe a los ocho positivos originales.''')
code('''checks = []
for condition in ['oracle','retrieved']:
    b = evaluation.final_summary['by_condition'][condition]
    checks.append({'contexto': condition, 'esquema': b['native_schema_valid'], 'contrato': b['contract_valid'],
                   'contenido_original8': b['original8_positive_complete_content_local'], 'utilizables': b['usable_positive_with_contract_and_content']})
display(pd.DataFrame(checks))
assert len(evaluation.final_raw) == 24
assert len(evaluation.citations) == 44
assert sum(c['literal_quote_corresponds_to_registered_ref'] for c in evaluation.citations) == 12
print('Checks de fuentes originales: PASS')''')
md('''## 12. Evaluación end-to-end

Éxito documental=positivo completo/fundamentado con contrato o negativo con abstención de estado/motivo/contrato correctos. No implica autorización clínica. Usable Answer Rate se da sobre respondibles y sobre todas las consultas, sin confundir denominadores.

No hay medición causal aislada de comprensión en el tramo final. Recuperación, ranking, contexto, suficiencia, generación, esquema, semántica y citas se inspeccionan por evidencia disponible. El diagrama de etapas mantiene ocho positivos originales y **no** inventa un embudo monotónico: esquema puede ser válido con contenido incompleto.

Las comparaciones usan McNemar exacto sobre pares discordantes; muestras pequeñas/dependientes y multiplicidad no ajustada impiden conclusiones fuertes.''')
code('''evaluation.comparisons()
display(pd.DataFrame(evaluation.metrics).query("dataset.str.startswith('final12') and metric in ['end_to_end_success_documentary','usable_answer_rate_all_queries','usable_positive_rate','grounded_answer_rate']")[['dataset','metric','value','numerator','denominator']])
display(pd.DataFrame(evaluation.paired).head(8))''')
md('''## 13. Latencia y costes

Media, mediana, desviación estándar muestral, mínimo/máximo y percentiles empíricos de rango cercano. Con N=1 no se informan percentiles; con N<100 p99 es NA. p95 en muestras pequeñas no es un percentil operativo robusto.

Recuperación local e inferencia remota se mantienen separadas. Sus tiempos no se suman como E2E medido. Costes son estimaciones históricas, no factura ni precios actuales. Una solicitud histórica tiene uso desconocido; no se imputa cero. Los snapshots acumulados no se suman entre sí. Coste por respuesta utilizable=coste completo del brazo/positivos utilizables; NA si ninguno.''')
code('''display(pd.DataFrame(evaluation.latencies))
display(pd.DataFrame([evaluation.global_budget]))
metrics = pd.DataFrame(evaluation.metrics)
display(metrics[metrics.metric.isin(['cost_total_reported_usd','cost_per_usable_answer_usd','known_cost_including_prior_pilot_usd'])][['dataset','model','metric','value','numerator','denominator','missing']])''')
md('''## 14. Visualizaciones

Solo métricas con datos existentes: matrices, heatmap del microbenchmark emparejado, Precision/Recall/F1 con cobertura, curvas @K, MRR/MAP/nDCG, configuraciones anteriores, Oracle/Retrieved, respaldo/completitud, citas técnicas, errores, abstenciones, dimensiones del pipeline, coste/calidad y latencia. La cronología usa paneles con alcances distintos; no se interpreta como una curva de mejora clínica. Curvas ROC/PR se limitan al NLI sintético con scores continuos.

Cada figura se guarda como PNG de 300 dpi y SVG; el notebook incluye vistas de todos los gráficos.''')
code('''evaluation.plot()
for name in evaluation.figures:
    display(Image(filename=str(ROOT / 'evaluation' / 'figures' / (name + '.png')), width=900))
print(len(evaluation.figures), 'figuras × PNG/SVG')''')
md('''## 15. Análisis de errores

Los errores no se reparan. Las categorías pueden superponerse por consulta y no se suman como si fueran casos únicos. Se conservan falsos sufficient, fallos de contrato/cita, contenido incompleto, abstención con evidencia, motivos no respaldados, fuente incorrecta en Strict Tool y repetición global del ID restringido. No se atribuye automáticamente todo al generador: referencias y reglas contractuales también limitan el resultado.''')
code('''display(pd.DataFrame(evaluation.errors))
print('IDs no ejecutados:', evaluation.ids_summary['not_executed'])''')
md('''## 16. Conclusiones

La recuperación final encuentra toda la evidencia seleccionada para los ocho positivos originales; el resultado generativo utilizable cae a 0/8 Oracle y 1/9 Retrieved. El principal fallo observado es el contrato de referencias/citas y la completitud, con una abstención innecesaria. El esquema perfecto del tramo final no demuestra contenido correcto ni utilidad.

El microbenchmark permite comparar mecanismos en seis reglas ficticias; no autoriza un ranking clínico de modelos. Qwen y Nova en otros datasets se describen por separado. El informe generado responde a las 16 preguntas de la defensa e incluye una tabla ejecutiva con unidad, referencia y limitación.''')
code('''evaluation.unavailable()
metrics = evaluation.export()
display(metrics[(metrics.dataset.isin(['final12_oracle','final12_retrieved'])) & metrics.metric.isin(['schema_compliance','contract_compliance','original8_complete_grounded','usable_positive_rate','citation_exact_resolvable_rate','correct_abstention_rate'])][['metric','value','numerator','denominator','dataset','model','reference_type','limitation']])
print('Entregables:', ROOT / 'evaluation')''')
md('''## 17. Limitaciones

Sin revisión humana de outputs, sin gold clínico independiente, datos de desarrollo, referencias incompletas/provisionales, muestras pequeñas y agrupadas por documento/pregunta. El final procede de una publicación; no se extrapola a práctica clínica. Ausencia de significación no significa equivalencia.

Tasa clínica de alucinación, semántica exhaustiva de citas, preservación exhaustiva de condiciones/fuerza/incertidumbre, latencia E2E conjunta, coste factura y recursos homogéneos permanecen NA. El holdout se excluye expresamente. No se reactiva generación ni se cambia ninguna guarda.

`input_manifest.json` conserva los hashes de todos los artefactos leídos. `verification.json` registra el contraste de los resultados congelados. `requirements-evaluation.txt` y `environment.json` describen el entorno; no se cambian requirements operativos.''')
code('''assert network_attempts == [], network_attempts
for relative, expected in evaluation.inputs.items():
    assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected
assert not any('holdout' in p.lower() for p in evaluation.inputs)
verification = json.loads((ROOT / 'evaluation' / 'verification.json').read_text())
verification.update(notebook_checks_passed=True, attempted_network_connections=len(network_attempts),
                    notebook_code_cells_executed=sum(c.cell_type == 'code' for c in []))
# El ejecutor añade después el recuento real de celdas y el estado de ejecución.
verification.pop('notebook_code_cells_executed')
(ROOT / 'evaluation' / 'verification.json').write_text(json.dumps(verification, ensure_ascii=False, indent=2) + '\\n')
display(pd.DataFrame([verification]))
print('Finalizado sin inferencias; integridad de entradas verificada.')''')
nb=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (offline Dental AI)','language':'python','name':'python3'},'language_info':{'name':'python','version':sys.version.split()[0]}})
path=HERE/'Dental_AI_Model_Evaluation.ipynb'
nbformat.write(nb,path)
if '--execute' in sys.argv:
    km=KernelManager(kernel_name='python3')
    km._kernel_spec=KernelSpec(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Python offline Dental AI',language='python')
    client=NotebookClient(nb,km=km,timeout=300,resources={'metadata':{'path':str(HERE.parent)}},allow_errors=False)
    try:
        client.execute()
    finally:
        nbformat.write(nb,path)
    errors=[o for c in nb.cells if c.cell_type=='code' for o in c.get('outputs',[]) if o.output_type=='error']
    assert not errors,errors
    executed=sum(c.cell_type=='code' and c.execution_count is not None for c in nb.cells)
    verification=json.loads((HERE/'verification.json').read_text());verification.update(notebook_executed=True,notebook_code_cells_executed=executed,notebook_errors=0)
    (HERE/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
    print(f'Executed {executed} code cells; {len(nb.cells)} cells total; no errors.')
