"""Ejemplos nuevos de desarrollo, no holdout; labels de intención explícitos."""
import hashlib,json,resource
from pathlib import Path
from time import perf_counter
from collections import Counter
from semantic_evaluators import NLIEngine
from query_understanding_semantic import SemanticQueryUnderstanding
from query_utils import classify_query
ROOT=Path(__file__).resolve().parent
EXAMPLES=[
('N01','¿Cómo se maneja una lesión cavitada en esmalte?', 'caries',None,None),
('N02','¿Qué hacer documentalmente cuando una pieza sale completamente de su alveolo tras un golpe?', 'traumatologia',None,None),
('N03','¿Qué cuidados describe una guía después de retirar una muela del juicio?', 'cirugia_bucal',None,None),
('N04','¿Cómo interpreta la guía una lesión de origen pulpar?', 'caries',None,None),
('N05','¿Qué opciones recoge para dolor después de la extracción de una pieza?', 'cirugia_bucal',None,None),
('N06','¿Qué riesgos describe la guía sobre fármacos para el dolor dental?', 'farmacologia',None,None),
('N07','¿Qué recomienda el documento para un diente hundido tras un accidente?', 'traumatologia',None,None),
('N08','¿Cómo se evalúa una cordal retenida?', 'cirugia_bucal',None,None),
('N09','¿Qué información hay sobre dientes de leche desplazados por un golpe?', 'traumatologia','pediatrica','temporal'),
('N10','¿Qué describe una guía sobre dientes definitivos que salieron del alveolo?', 'traumatologia',None,'permanente'),
('N11','¿Qué medidas documentales se describen para una lesión cariosa en un menor?', 'caries','pediatrica',None),
('N12','¿Qué tratamientos conservadores se estudian en personas mayores de edad con caries?', 'caries','adulta',None),
('N13','¿Qué dice la guía de AAPD sobre indicaciones de antibióticos en odontología?', 'antibioterapia',None,None),
('N14','Necesito la posición de IADT sobre un diente avulsionado.', 'traumatologia',None,None),
('N15','Busco recomendaciones publicadas por SECIB para cordales retenidas.', 'cirugia_bucal',None,None),
('N16','¿Qué criterios presenta AEMPS-PRAN para indicar antimicrobianos en infecciones bucales?', 'antibioterapia',None,None),
('N17','Quiero consultar a ADA sobre tratamiento conservador de caries.', 'caries',None,None),
('N18','Según SEIP, ¿qué se describe del uso de antibióticos?', 'antibioterapia',None,None),
('N19','¿Habrá lluvia mañana?', None,None,None),
('N20','¿Cómo se prepara una tortilla?', None,None,None),
('N21','Quiero aprender a invertir en bonos.', None,None,None),
('N22','¿Qué significa una raíz todavía en desarrollo en un diente avulsionado?', 'traumatologia',None,None),
('N23','¿Cómo cambia el manejo de la avulsión con la raíz ya terminada?', 'traumatologia',None,None),
('N24','Compara caries en piezas de leche y definitivas, sin proponer medicamentos.', 'caries',None,'comparativa'),
]
SOURCE_EXPECTED={'N13':'AAPD','N14':'IADT','N15':'SECIB','N16':'AEMPS-PRAN','N17':'ADA','N18':'SEIP'}


def main():
    from experiment_paths import output_directory
    output_dir=output_directory(ROOT/'data/experimentos/semantic_20261205')
    if (output_dir/'query_understanding.json').exists():raise FileExistsError('Usa --output-dir con un directorio nuevo')
    start=perf_counter();engine=NLIEngine();layer=SemanticQueryUnderstanding(engine);load=perf_counter()-start;rows=[]
    for id,q,topic,pop,dent in EXAMPLES:
        t=perf_counter();sem=layer.understand(q);base=classify_query(q)
        rows.append({'id':id,'question':q,'expected_ai_provisional':{'topic':topic,'population':pop,'dentition':dent,'organization':SOURCE_EXPECTED.get(id)},
                     'baseline':base,'semantic':sem,'latency_ms':(perf_counter()-t)*1000})
    challenge=json.loads((ROOT/'data/challenge_dataset_v1_provisional.json').read_text())['cases']
    unknown=[c for c in challenge if not classify_query(c['question'])['topics']]
    source=[c for c in challenge if c['labels']['source_compatibility']=='incompatible']
    analyses=[]
    for c in {c['id']:c for c in unknown+source}.values():
        analyses.append({'id':c['id'],'question':c['question'],'semantic':layer.understand(c['question']),
                         'historical_unknown_topic':c in unknown,'historical_source_incompatibility':c in source})
    def topic_correct(r,topics):
        expected=r['expected_ai_provisional']['topic'];return expected in topics if expected else not topics
    summary={'new_examples':len(rows),'baseline_topic_agreement':sum(topic_correct(r,r['baseline']['topics']) for r in rows)/len(rows),
             'semantic_topic_agreement':sum(topic_correct(r,r['semantic']['topics']) for r in rows)/len(rows),
             'source_entities_new_correct':sum(r['semantic']['requested_organization']==SOURCE_EXPECTED[r['id']] for r in rows if r['id'] in SOURCE_EXPECTED),
             'source_entities_new_n':len(SOURCE_EXPECTED),'historical_unknown_topic_n':len(unknown),
             'historical_unknown_now_topic_recognized':sum(bool(a['semantic']['topics']) for a in analyses if a['historical_unknown_topic']),
             'historical_source_requested_AAPD_detected':sum(a['semantic']['requested_organization']=='AAPD' for a in analyses if a['historical_source_incompatibility']),
             'load_seconds':load,'peak_process_rss_bytes_macos':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    out=output_dir/'query_understanding.json'
    with out.open('x') as stream:json.dump({'summary':summary,'new_examples':rows,'historical_error_analysis':analyses,
        'limitations':['Ejemplos nuevos de desarrollo anotados por IA, no holdout ni anotación humana.',
                       'La selección de etiquetas de tema se fija antes de inferir; desacuerdos no se corrigen retrospectivamente.',
                       'Se informan todas las dimensiones por separado en resultados individuales.',
                       'Detectar un tema en un antiguo unknown no demuestra que sea correcto.'],
        'module_sha256':{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['query_understanding_semantic.py','evaluate_query_understanding.py','semantic_evaluators.py']}},stream,ensure_ascii=False,indent=2)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
