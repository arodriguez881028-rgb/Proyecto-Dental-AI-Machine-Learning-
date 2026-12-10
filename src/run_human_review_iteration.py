"""Una comparación de desarrollo tras revisión humana; no publica ni aprueba salidas.

Conserva entradas/planes/variantes archivados y cambia solo el system prompt.
Seis positivos revisados y seis negativos históricos con referencia IA provisional.
El ledger, autorización y presupuesto son los globales; cero reintentos inciertos.
"""
import argparse
import copy
import hashlib
import json
import subprocess
import ssl
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

from bedrock_research import BedrockResearchJudge, ResearchBlocked, OUT, ROOT, budget_summary
from grounded_answers import MODEL_ANSWER_SCHEMA, align_model_answer, audit_answer, digest
from structured_generation import REVIEW_CANDIDATE_SYSTEM, PROMPT_VERSION


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def prepare(folder, reviews):
    folder, reviews = Path(folder).resolve(), Path(reviews).resolve()
    if not folder.is_relative_to(OUT.resolve()):
        raise ValueError('Usar una carpeta nueva dentro del presupuesto global')
    folder.mkdir(parents=True, exist_ok=True)
    validator = reviews.parent.parent/'validate_reviews.py'
    checked = subprocess.run([sys.executable, '-B', str(validator), '--reviews', str(reviews)],
                             capture_output=True, text=True, check=True)
    reviewed = json.loads(reviews.read_text())
    entries = reviewed['entries']
    if len(entries) != 6 or any(e['reviewer'] is None or e['recorded_at'] is None for e in entries):
        raise ValueError('Revisión de seis salidas y metadatos requerida')
    histograms = {}
    for key in ('faithfulness', 'completeness', 'relevance', 'negation_preservation',
                'condition_exception_preservation', 'source_attribution',
                'translation_fidelity', 'citation_support'):
        if any(e['human_judgments'][key] is None for e in entries):
            raise ValueError('Juicios globales pendientes')
        histograms[key] = dict(Counter(str(e['human_judgments'][key]) for e in entries))
    write_new(folder/'baseline_human_summary.json', {
        'review_path': str(reviews), 'review_file_sha256': hashlib.sha256(reviews.read_bytes()).hexdigest(),
        'validation': json.loads(checked.stdout), 'global_score_histograms': histograms,
        'review_scope': '6 outputs, 3 repeated development questions, one self-declared dentist',
        'independent_clinical_validation': False, 'guard_approvals_created': 0})
    jobs = []
    run_id = folder.name
    for phase in ('P2_generation', 'P2_generation_neutral'):
        archived = json.loads((OUT/(phase+'_suite.json')).read_text())
        for case in archived['cases']:
            if case['id'] not in ('CC01','CC02','CC03','CC01N','CC02N','CC03N'):
                raise ValueError('Caso fuera de la comparación fija')
            job = copy.deepcopy(case)
            is_negative = case['id'].endswith('N')
            if not is_negative:
                matches = [e for e in entries if e['phase']==phase and e['archived_case_id']==case['id']]
                if len(matches)!=1 or matches[0]['question']!=case['question'] or matches[0]['context']!=case['passages']:
                    raise ValueError('Input no coincide con revisión histórica')
                job['baseline_review_entry_id'] = matches[0]['entry_id']
                job['baseline_output_sha256'] = matches[0]['hashes']['output_sha256']
            job['archived_phase'], job['archived_id'] = phase, case['id']
            job['id'] = run_id+':'+phase+':'+case['id']
            job['messages'][0]['content'] = REVIEW_CANDIDATE_SYSTEM.replace('submit_grounded_answer','submit_evaluation')
            assert job['messages'][1:] == case['messages'][1:]
            job['input_messages_sha256'] = digest(job['messages'])
            job['reference_status'] = 'AI_provisional_negative_not_human' if is_negative else 'human_reviewed_baseline_new_output_unreviewed'
            jobs.append(job)
    if len(jobs)!=12:
        raise ValueError('Solo doce intentos, sin búsqueda de prompts')
    suite={'phase':'P2_generation', 'cases':jobs, 'prompt_version':PROMPT_VERSION,
           'model_id':'eu.amazon.nova-2-lite-v1:0','temperature':0,'max_tokens':1000,
           'schema_sha256':digest(MODEL_ANSWER_SCHEMA),
           'created_at':datetime.now(timezone.utc).isoformat(),
           'experimental_change':'system_prompt_only; same question, evidence, component plans, schema and provider',
           'guided_plan_contains_answer_scaffolding':True,
           'holdout_used':False,'max_attempts':12,'retries':0,'release_allowed':False,
           'human_labels_sent_to_provider':False,'reference_file_sha256':hashlib.sha256(reviews.read_bytes()).hexdigest()}
    write_new(folder/'suite.json',suite)
    return {'prepared_cases':len(jobs),'inferences':0,'suite_sha256':digest(suite)}


def preflight(folder):
    """Lectura de tarifas y disponibilidad actuales; sin tocar los snapshots antiguos."""
    import boto3
    import certifi
    from botocore.config import Config
    url='https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/eu-west-1/index.json'
    with urlopen(url, timeout=30, context=ssl.create_default_context(cafile=certifi.where())) as response:
        price=json.load(response)
    rates=[]
    wanted={'EU-Nova2.0Lite-input-tokens','EU-Nova2.0Lite-output-tokens'}
    for sku,p in price['products'].items():
        usage=p['attributes'].get('usagetype')
        if usage in wanted:
            for term in price['terms']['OnDemand'].get(sku,{}).values():
                for dim in term['priceDimensions'].values():
                    rates.append({'usage':usage,'unit':dim['unit'],'usd':dim['pricePerUnit']['USD']})
    cached=json.loads((OUT/'pricing.json').read_text())
    expected=sorted((r['usage'],r['unit'],float(r['usd'])) for r in cached['rates'])
    observed=sorted((r['usage'],r['unit'],float(r['usd'])) for r in rates)
    if expected!=observed:
        raise ValueError('Tarifa cambió: no ejecutar con el ledger configurado a otra tarifa')
    client=boto3.client('bedrock',region_name='eu-west-1',
                        config=Config(connect_timeout=5,read_timeout=20,retries={'max_attempts':0}))
    availability=client.get_inference_profile(inferenceProfileIdentifier='eu.amazon.nova-2-lite-v1:0')
    if availability.get('status')!='ACTIVE':
        raise ValueError('Perfil no activo')
    write_new(folder/'preflight.json',{
        'checked_at':datetime.now(timezone.utc).isoformat(),'price_source':url,
        'publication_date':price.get('publicationDate'),'rates':rates,
        'cached_rates_match':True,'availability':availability['status'],
        'inference_calls':0,'budget_before':budget_summary()})


def execute(folder):
    folder=Path(folder).resolve()
    suite_path=folder/'suite.json';suite=json.loads(suite_path.read_text())
    if suite['schema_sha256']!=digest(MODEL_ANSWER_SCHEMA) or suite['prompt_version']!=PROMPT_VERSION:
        raise ValueError('Código difiere del plan congelado')
    if not (folder/'preflight.json').exists():
        preflight(folder)
    judge=BedrockResearchJudge(phase='P2_generation', enabled=True, suite_path=suite_path)
    existing={p.stem:json.loads(p.read_text()) for p in (folder/'cases').glob('*.json')} if (folder/'cases').exists() else {}
    (folder/'cases').mkdir(exist_ok=True)
    rows=[]
    for index,job in enumerate(suite['cases'],1):
        name=f'{index:02}'
        if name in existing:
            row=existing[name]
            if row['input_messages_sha256']!=job['input_messages_sha256']:
                raise ValueError('Resultado previo no coincide')
            rows.append(row);continue
        judge.case_id=job['id']
        # Recuperar fallos ya registrados sin volver a intentar la inferencia.
        events=[json.loads(line) for line in (OUT/'budget.jsonl').read_text().splitlines() if line.strip()]
        failed=[e for e in events if e.get('event')=='failed' and e.get('key')=='P2_generation:'+job['id']]
        if failed:
            if len(failed)!=1 or failed[0]['suite_sha256']!=digest(suite):
                raise ResearchBlocked('Fallo previo no coincide con suite')
            judge.last_record=failed[0];judge.last_usage=failed[0].get('usage',{})
        else:
            try:
                payload=judge.request(job['messages'],MODEL_ANSWER_SCHEMA,max_tokens=1000)
            except ResearchBlocked:
                if judge.last_record.get('error')!='ValidationError':
                    raise
        schema_error=judge.last_record.get('error')
        if schema_error:
            if schema_error!='ValidationError':
                raise ResearchBlocked('Fallo previo de transporte/proveedor: detener sin reintento')
            payload=judge.last_record['response']['output']['message']['content'][0]['toolUse']['input']
        row={'id':job['id'],'archived_phase':job['archived_phase'],'archived_id':job['archived_id'],
             'input_messages_sha256':job['input_messages_sha256'],'raw_payload':payload,
             'usage':judge.last_usage,'latency_seconds':judge.last_record.get('latency_seconds'),
             'request_sha256':judge.last_record['request_sha256'],
             'release_allowed':False,'human_judgments':None}
        if schema_error:
            row['schema_error']=schema_error
        try:
            row['payload']=align_model_answer(payload,job['passages'])
            row['output_sha256']=digest(row['payload'])
            row['audit']=audit_answer(row['payload'],job['passages'],job['components'])
        except ValueError as exc:
            row['alignment_error']=str(exc)
        write_new(folder/'cases'/(name+'.json'),row);rows.append(row)
        print(f'Comparación acotada {index}/12: {job["archived_phase"]}:{job["archived_id"]}',flush=True)
    report={'cases':len(rows),'structurally_valid':sum(r.get('audit',{}).get('structurally_valid',False) for r in rows),
            'positive_structurally_valid':sum(r.get('audit',{}).get('structurally_valid',False) for r in rows if not r['archived_id'].endswith('N')),
            'positive_answers':sum(r['raw_payload']['status']=='answer' for r in rows if not r['archived_id'].endswith('N')),
            'positive_n':6,
            'negative_abstentions_AI_reference':sum(r['raw_payload']['status']=='abstention' for r in rows if r['archived_id'].endswith('N')),
            'negative_n':6,'human_output_reviews':0,'human_semantic_improvement':None,
            'negative_valid_abstentions':sum(r['raw_payload']['status']=='abstention' and r.get('audit',{}).get('structurally_valid',False) for r in rows if r['archived_id'].endswith('N')),
            'budget_after':budget_summary(),'release_allowed':False,
            'limitations':'Development questions used for prompt tuning; 3 unique positive inputs, 2 scaffold variants. No held-out clinical validation. Structural coverage is not semantic completeness.'}
    write_new(folder/'results_summary.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',required=True,type=Path)
    parser.add_argument('--reviews',type=Path)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    result=execute(args.folder) if args.execute else prepare(args.folder,args.reviews)
    print(json.dumps(result,ensure_ascii=False,indent=2))
