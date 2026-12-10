"""Comparación local del pipeline con extracción Nova cacheada; no usa holdout.

No vuelve a llamar a Bedrock. La suficiencia y el guard operativos se conservan;
no se simulan aprobaciones humanas para obtener generaciones clínicas.
"""
import json
from collections import Counter
from time import perf_counter
from bedrock_research import ROOT,OUT,budget_summary
from bedrock_recorded_query import RecordedBedrockQueryUnderstanding
from grounded_answers import digest
from rag_app import run_query


def main():
    suite=json.loads((OUT/'P1_query_suite.json').read_text());layer=RecordedBedrockQueryUnderstanding();rows=[]
    checkpoint=OUT/'P4_e2e_results.jsonl'
    old=[json.loads(l) for l in checkpoint.read_text().splitlines()] if checkpoint.exists() else []
    existing={(r['id'],r['variant']):r for r in old}
    for c in suite['cases']:
        for variant,understanding in [('baseline',None),('nova_recorded_merge',layer)]:
            key=(c['id'],variant)
            if key in existing:rows.append(existing[key]);continue
            t=perf_counter();r=run_query(c['question'],ROOT/'data/indice_v2.sqlite3',mode='rag',understanding=understanding)
            row={'id':c['id'],'variant':variant,'question':c['question'],'latency_seconds':perf_counter()-t,'result':r,
                'trace':{'query_understanding':'baseline' if understanding is None else 'recorded_nova_no_api',
                    'hybrid_retrieval':'executed' if 'candidate_count' in r else 'not_observed_query_blocked_or_error',
                    'context':'executed' if any('clinical_context' in p for p in r['passages']) else 'not_observed',
                    'evidence_validation':'executed' if any('evidence_validation' in p for p in r['passages']) else 'not_observed',
                    'semantic_sufficiency':'executed' if 'sufficiency' in r else 'not_observed',
                    'generation_guard':'executed' if 'guard' in r else 'not_observed',
                    'generator':'not_run_no_human_approved_store','citation_validation':'not_run_no_generated_answer'}}
            with checkpoint.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
            rows.append(row)
    report={'scope':'development_same_queries_cached_extractions_no_remote_calls','suite_sha256':digest(suite),
        'holdout_evaluated':False,'new_remote_calls':0,'clinical_generations':0,'budget':budget_summary(),'variants':{}}
    for variant in ('baseline','nova_recorded_merge'):
        selected=[r for r in rows if r['variant']==variant]
        report['variants'][variant]={'n':len(selected),'with_passages':sum(bool(r['result']['passages']) for r in selected),
            'statuses':dict(Counter(r['result']['status'] for r in selected)),
            'reasons':dict(Counter(r['result'].get('reason') for r in selected)),
            'source_grounding_errors':[r['id'] for r in selected if r['result'].get('classification',{}).get('semantic_understanding',{}).get('source_grounding_error')]}
    with (OUT/'P4_e2e_report.json').open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
