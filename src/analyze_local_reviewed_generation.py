"""Métricas mecánicas y de estado sobre el piloto local; no juez clínico."""
import json
import math
import statistics
from pathlib import Path
from jsonschema import Draft202012Validator
from grounded_answers import MODEL_ANSWER_SCHEMA,digest
from evaluate_human_references import OUT


def ratio(n,d):return n/d if d else None


def analyze(folder=OUT):
    folder=Path(folder);suite=json.loads((folder/'local_generation_suite.json').read_text())
    results=json.loads((folder/'local_generation_results.json').read_text())
    rows=results['cases'];jobs={c['id']:c for c in suite['cases']}
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Casos duplicados')
    events=[json.loads(l) for l in (folder/'local_generation_attempts.jsonl').read_text().splitlines()]
    reserved=[r for r in events if r['event']=='attempt_reserved'];completed=[r for r in events if r['event']=='completed']
    if len(rows)!=len(reserved) or len(rows)!=len(completed):raise ValueError('Diario incompleto')
    details=[]
    for r in rows:
        job=jobs[r['id']]
        if digest(job['request'])!=r['request_sha256']:raise ValueError('Entrada alterada')
        raw=r.get('raw_model_payload');valid=raw is not None and not list(Draft202012Validator(MODEL_ANSWER_SCHEMA).iter_errors(raw))
        details.append({'id':r['id'],'human_expected_status':job['expected_status_human'],
            'response_received':'response' in r,'raw_schema_valid':valid,'predicted_status':raw.get('status') if valid else None,
            'raw_status_correct':bool(valid and raw['status']==job['expected_status_human']),
            'citation_alignment_succeeded':'payload' in r,'contract_valid':r.get('audit',{}).get('structurally_valid',False),
            'errors':r.get('audit',{}).get('errors',[])+([r['validation_error']] if r.get('validation_error') else []),
            'error_type':r.get('error'),'human_semantic_adjudication':None,'release_allowed':False})
    validrows=[r for r in details if r['raw_schema_valid']]
    predicted_abstentions=[r for r in validrows if r['predicted_status']=='abstention']
    expected_abstentions=[r for r in validrows if r['human_expected_status']=='abstention']
    latencies=sorted(r['latency_seconds'] for r in rows)
    report={'planned_cases':len(jobs),'attempts':len(rows),'provider_responses':sum(r['response_received'] for r in details),
        'raw_schema_valid':sum(r['raw_schema_valid'] for r in details),
        'citation_alignment_succeeded':sum(r['citation_alignment_succeeded'] for r in details),
        'contract_valid':sum(r['contract_valid'] for r in details),
        'status_agreement_all_attempts':{'correct':sum(r['raw_status_correct'] for r in details),'denominator':len(rows),
            'value':ratio(sum(r['raw_status_correct'] for r in details),len(rows))},
        'abstention_precision_raw_schema_valid':ratio(sum(r['human_expected_status']=='abstention' for r in predicted_abstentions),len(predicted_abstentions)),
        'abstention_recall_raw_schema_valid':ratio(sum(r['predicted_status']=='abstention' for r in expected_abstentions),len(expected_abstentions)),
        'status_denominator':len(validrows),'invalid_outputs_excluded_from_abstention_metrics':len(rows)-len(validrows),
        'answers_on_human_insufficient_or_wrong_source':[r['id'] for r in validrows if r['human_expected_status']=='abstention' and r['predicted_status']=='answer'],
        'latency_seconds':{'n':len(latencies),'p50':statistics.median(latencies) if latencies else None,
            'p95_nearest_rank':latencies[math.ceil(.95*len(latencies))-1] if latencies else None},
        'local_tokens_reported':{'input':sum(r.get('usage',{}).get('prompt_eval_count') or 0 for r in rows),
            'output':sum(r.get('usage',{}).get('eval_count') or 0 for r in rows)},
        'aws_calls':0,'estimated_additional_aws_cost_usd':0,'human_output_reviews':0,
        'human_faithfulness':None,'human_completeness':None,'human_translation_fidelity':None,'clinical_release_allowed':False,
        'cases':details,'limitations':['Primeras pasadas de suficiencia de contexto, no revisión humana de estas salidas.',
            'Estado acertado no implica contrato válido ni respuesta completa o fiel.',
            'Campo language=es no prueba traducción correcta.',
            'Planes neutrales, temperatura0, seed42, num_ctx8192; no equivalencia de configuración con Nova.',
            'No se midió memoria total ni coste eléctrico local; coste AWS adicional0 no significa cómputo gratuito.']}
    with (folder/'local_generation_analysis.json').open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    return report


if __name__=='__main__':print(json.dumps({k:v for k,v in analyze().items() if k!='cases'},ensure_ascii=False,indent=2))
