"""Recorre casos de desarrollo con índice congelado y generación bloqueada.

La referencia seleccionada sirve para hit de fragmento/página/documento;
no etiqueta como irrelevante todo fragmento no anotado ni calcula Precision@K.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter
from grounded_answers import digest
from rag_app import run_query

ROOT=Path(__file__).resolve().parent


def evaluate(manifest, db_path, runner=run_query):
    rows=[]
    for c in manifest['cases']:
        started=perf_counter()
        result=runner(c['question'],db_path,mode='rag')
        passages=result.get('passages',[])
        selected=c['passages']
        retrieved='candidate_count' in result
        stages={'query':'executed','retrieval':'executed' if retrieved else 'not_observable_or_query_gate_stopped',
                'context':'executed' if any('clinical_context' in p for p in passages) else 'not_observed',
                'evidence_validation':'executed' if any('evidence_validation' in p for p in passages) else 'not_observed',
                'semantic_sufficiency':'executed' if 'sufficiency' in result else 'not_observed',
                'generation_guard':'executed' if 'guard' in result else 'not_observed',
                'generator':'not_run_no_approved_review_store','citation_validation':'not_run_no_generated_answer',
                'outcome':result.get('status')}
        rows.append({'id':c['id'],'question':c['question'],'latency_seconds':perf_counter()-started,
            'stages':stages,'selected_reference_chunk_hit':any(p.get('chunk_id')==s['chunk_id'] for p in passages for s in selected),
            'selected_reference_page_hit':any((p['source'],p['page'])==(s['source'],s['page']) for p in passages for s in selected),
            'selected_reference_document_hit':any(p['source']==s['source'] for p in passages for s in selected),
            'result':result})
    return {'manifest_sha256':digest(manifest),'db_sha256':hashlib.sha256(Path(db_path).read_bytes()).hexdigest(),
        'scope':'development_local_no_remote_inference','holdout_evaluated':False,'remote_calls':0,
        'cases':rows,'summary':{'cases':len(rows),'statuses':dict(Counter(r['result']['status'] for r in rows)),
            'reasons':dict(Counter(r['result'].get('reason','none') for r in rows)),
            'retrieval_completed':sum('candidate_count' in r['result'] for r in rows),
            'with_passages':sum(bool(r['result']['passages']) for r in rows),
            **{metric:sum(r[metric] for r in rows) for metric in ('selected_reference_chunk_hit','selected_reference_page_hit','selected_reference_document_hit')}},
        'limitations':['Los hits se refieren solo a evidencias seleccionadas, no a relevancia exhaustiva.',
            'La abstención conservadora no demuestra utilidad clínica ni exactitud del generador.',
            'Clasificador léxico congelado: consultas inglesas y algunas formulaciones españolas pueden fallar antes de recuperar.',
            'La evaluación aislada del generador sigue pendiente de revisión y nueva autorización.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'data/documental_evaluation_v1/manifest.json')
    parser.add_argument('--db',type=Path,default=ROOT/'data/indice_v2.sqlite3')
    parser.add_argument('--output',type=Path,default=ROOT/'data/documental_evaluation_v1/e2e_local.json')
    args=parser.parse_args();report=evaluate(json.loads(args.manifest.read_text()),args.db)
    with args.output.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report['summary'],ensure_ascii=False,indent=2))


if __name__=='__main__':main()
