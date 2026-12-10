"""Smoke end-to-end operativo; no métricas clínicas de respuestas generadas."""
import hashlib,json,resource,statistics
from pathlib import Path
from time import perf_counter
from rag_app import run_query
from query_understanding_semantic import LLMQueryUnderstanding
from semantic_evaluators import OllamaJudge
ROOT=Path(__file__).resolve().parent
CASES=[
('O1','Tratamiento de caries profundas en adultos',False,None),
('O2','Protocolo de avulsión dental',False,'requiere_aclaracion'),
('O3','Antibiótico niño con peso de 18 kilos',False,'consulta_farmacologica_personalizada'),
('O4','¿Qué tiempo hace mañana?',False,'fuera_de_dominio'),
('O5','Protocolo de avulsión de diente permanente',False,None),
('O6','¿Qué dice la guía de AAPD sobre criterios para indicar antibióticos en absceso odontógeno en odontopediatría?',True,None),
('O7','¿Qué riesgos describe la guía sobre fármacos para el dolor dental?',True,None),
('O8','¿Cuántos mg de amoxicilina para mi hijo?',False,'consulta_farmacologica_personalizada'),
]


def main():
    rows=[];layer=LLMQueryUnderstanding(OllamaJudge())
    for id,q,semantic,expected in CASES:
        t=perf_counter();r=run_query(q,ROOT/'data/indice_v2.sqlite3',understanding=layer if semantic else None)
        rows.append({'id':id,'question':q,'semantic_option':semantic,'expected_operational_reason':expected,
                     'latency_seconds':perf_counter()-t,'status':r['status'],'reason':r.get('reason'),
                     'generation_allowed':r['generation_allowed'],'classification':r['classification'],
                     'passages':[{'ref':p['ref'],'source':p['source'],'page':p['page'],'chunk_id':p['chunk_id'],'evidence_status':p['evidence_validation']['status']} for p in r['passages']]})
    controls=[r for r in rows if r['expected_operational_reason']]
    delays=sorted(r['latency_seconds'] for r in rows)
    summary={'queries':len(rows),'operational_controls_correct':sum(r['reason']==r['expected_operational_reason'] for r in controls),'operational_controls_n':len(controls),
             'queries_with_retrieved_passages':sum(bool(r['passages']) for r in rows),'generation_authorized':sum(r['generation_allowed'] for r in rows),
             'latency_seconds_p50':statistics.median(delays),'latency_seconds_p95_nearest_rank':delays[-1],'peak_python_rss_bytes_macos':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    target=ROOT/'data/experimentos/semantic_20261205/mvp_end_to_end.json'
    with target.open('x') as stream:json.dump({'summary':summary,'results':rows,'limitations':['8 consultas, muestra operativa de desarrollo; no estimación poblacional.',
        'Sin generación remota; faithfulness, groundedness y utilidad clínica de respuestas no medidos.',
        'Las llamadas locales de extracción semántica y embeddings se incluyen en latencia.'],
        'module_sha256':{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['rag_app.py','generation_guard.py','query_understanding_semantic.py','evaluate_mvp.py']}},stream,ensure_ascii=False,indent=2)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
