"""Mismos ejemplos de desarrollo, extractor LLM; no usa el holdout."""
import hashlib,json
from pathlib import Path
from time import perf_counter
from evaluate_query_understanding import EXAMPLES,SOURCE_EXPECTED
from semantic_evaluators import OllamaJudge
from query_understanding_semantic import LLMQueryUnderstanding
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data/experimentos/semantic_20261205'


def main():
    global OUT
    from experiment_paths import output_directory
    OUT=output_directory(OUT)
    if (OUT/'query_understanding_llm.json').exists():raise FileExistsError('Usa --output-dir con un directorio nuevo')
    nli=json.loads((OUT/'query_understanding.json').read_text()); layer=LLMQueryUnderstanding(OllamaJudge())
    jobs=[{'id':i,'question':q,'expected':{'topic':t,'population':p,'dentition':d,'organization':SOURCE_EXPECTED.get(i)}} for i,q,t,p,d in EXAMPLES]
    jobs += [{'id':r['id'],'question':r['question'],'historical_unknown_topic':r['historical_unknown_topic'],'historical_source_incompatibility':r['historical_source_incompatibility']} for r in nli['historical_error_analysis']]
    run_sha=hashlib.sha256((Path(__file__).with_name('query_understanding_semantic.py').read_text()+json.dumps(jobs,sort_keys=True)).encode()).hexdigest()
    checkpoint=OUT/'query_llm_checkpoint.jsonl';rows=[]
    existing={r['id']:r for r in [json.loads(v) for v in checkpoint.read_text().splitlines()]} if checkpoint.exists() else {}
    if any(row.get('run_sha256') != run_sha for row in existing.values()):
        raise ValueError('Checkpoint de otra configuración; usa un directorio nuevo')
    for i,job in enumerate(jobs):
        if job['id'] in existing:row=existing[job['id']]
        else:
            t=perf_counter();row={**job,'prediction':layer.understand(job['question']),'latency_ms':(perf_counter()-t)*1000,'run_sha256':run_sha}
            with checkpoint.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        rows.append(row)
        if (i+1)%10==0:print(f'Query extractor {i+1}/{len(jobs)}',flush=True)
    new=[r for r in rows if 'expected' in r]
    correct=lambda r:r['expected']['topic'] in r['prediction']['topics'] if r['expected']['topic'] else not r['prediction']['topics']
    summary={'new_n':len(new),'topic_agreement':sum(correct(r) for r in new)/len(new),
             'source_entities_new_correct':sum(r['prediction']['requested_organization']==SOURCE_EXPECTED[r['id']] for r in new if r['id'] in SOURCE_EXPECTED),'source_entities_new_n':len(SOURCE_EXPECTED),
             'historical_unknown_recognized':sum(bool(r['prediction']['topics']) for r in rows if r.get('historical_unknown_topic')),
             'historical_source_AAPD_detected':sum(r['prediction']['requested_organization']=='AAPD' for r in rows if r.get('historical_source_incompatibility')),
             'errors':sum('error' in r['prediction'] for r in rows)}
    with (OUT/'query_understanding_llm.json').open('x') as f:json.dump({'summary':summary,'results':rows,'module_sha256':{s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in ['query_understanding_semantic.py','semantic_evaluators.py','evaluate_query_llm.py']},'limitations':['24 casos nuevos de desarrollo, referencias provisionales IA. No es holdout.','Mismo prompt único fijado antes de ejecutar; no se ajusta retrospectivamente.','Reconocer más temas no demuestra cobertura clínica ni autoriza generación.']},f,ensure_ascii=False,indent=2)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
