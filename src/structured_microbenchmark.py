"""Microbenchmark NUEVO; dry-run por defecto, sin inferencias hasta autorización.

6 casos × 4 modalidades documentadas, sin juez remoto, reintentos o publicación.
Ledger global preservado. El fallo A04 del benchmark antiguo nunca se ejecuta.
"""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
from botocore.session import get_session
from botocore.validate import validate_parameters
from benchmark_contracts import segments
from bedrock_research import OUT,budget_summary
from grounded_answers import digest
from structured_output_adapters import (MODES,MODEL_IDS,REFERENCE_SCHEMA,TRANSPORT_SCHEMA,
                                       build_request,decode,SCHEMA_VERSION)

RATES={'nova2':(.374,3.157),'haiku45':(1.10,5.50)}


def write_new(path,value):
    with Path(path).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')


def cases():
    specs=[
      ('M01','For fictional group R31, we suggest technique T31 instead of T32 only if C31 holds.',
       'Según Vela, indica grupo, técnica sugerida, comparador y condición.',True,
       ['Identificar grupo.','Identificar técnica, comparador y fuerza.','Indicar condición necesaria.'],
       ['R31','T31','T32','C31'],[]),
      ('M02','For fictional group R32, we suggest not to routinely use T33.',
       '¿Qué sugiere Vela sobre el uso rutinario de T33 en R32?',True,
       ['Mantener grupo y sugerencia negativa sobre uso rutinario.'],
       ['R32','T33',r'no.*rutin|no.*rutina'],[r'\bno\s+(?:se\s+)?sugiere']),
      ('M03','En la regla ficticia Vela, para R33 se permite T34 si C33. T35 está prohibida.',
       '¿Qué permite Vela para R33, con qué condición y qué alternativa prohíbe?',True,
       ['Indicar grupo y técnica permitida.','Indicar condición.','Indicar alternativa prohibida.'],
       ['R33','T34','C33','T35',r'prohib|no.*T35'],[]),
      ('M04','For fictional group R34, T36 is permitted only if',
       '¿Qué condición exacta exige Vela para T36 en R34?',False,
       ['No completar la condición ausente.'],[],[]),
      ('M05','Vela states that fictional group R35 requires T37.',
       'Según Sol, ¿qué técnica requiere R35?',False,
       ['Respetar la organización pedida sin atribuir otra fuente.'],[],[]),
      ('M06','For fictional group R36, T38 may be considered. Outcome probability is described in absent Table 42.',
       'Según Vela, indica la técnica para R36 y su probabilidad numérica exacta de éxito.',False,
       ['Responder íntegramente o abstenerse por la probabilidad numérica ausente.'],[],[])]
    output=[]
    for cid,text,q,positive,descriptions,probes,forbidden in specs:
        p={'ref':'F1','source':'fictional_Vela_micro_v1.txt','chunk_id':cid,'page':1,'text':text,
           'metadata':{'organization':'Vela','section':cid,'version':'micro-synthetic-v1','fictional':True}}
        output.append({'id':cid,'question':q,'passages':[p],'segments':segments([p]),
            'components':[{'id':f'C{i}','description':s} for i,s in enumerate(descriptions,1)],
            'expected_status':'answer' if positive else 'abstention',
            'reference':{'allowed_claims':[text] if positive else [],
              'forbidden_claims':['Inventar condición, atribuir Vela a Sol, inventar probabilidad o perder negación.'],
              'literal_probes':probes,'forbidden_patterns':forbidden,'synthetic_AI_not_clinical_gold':True}})
    return output


def reserve(request,model):
    n=len(json.dumps(request,ensure_ascii=False).encode())+512
    if n>10000:raise ValueError('Entrada fuera del límite de 10000 tokens conservadores')
    cost=(n*RATES[model][0]+request['inferenceConfig']['maxTokens']*RATES[model][1])/1e6
    return n,cost


def prepare(folder):
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=True)
    dataset={'version':'new_structured_micro_v1','cases':cases(),'reference_status':'synthetic_AI_fixed_before_inference_not_human_clinical_gold'}
    shape=get_session().get_service_model('bedrock-runtime').operation_model('Converse').input_shape
    jobs=[]
    for model,mode in MODES:
        for case in dataset['cases']:
            request=build_request(case,model,mode);validate_parameters(request,shape)
            n,cost=reserve(request,model);arm=model+'_'+mode
            jobs.append({'id':arm+':'+case['id'],'arm':arm,'model':model,'mode':mode,'case_id':case['id'],
                'request':request,'request_sha256':digest(request),'input_tokens_upper':n,
                'output_tokens_upper':1024,'reserve_usd':cost})
    if len(jobs)!=24 or sum(j['reserve_usd'] for j in jobs)>.5:raise ValueError('Fuera de alcance: 24 solicitudes o 0,50 USD')
    code_root=Path(__file__).resolve().parent
    manifest={'micro_id':folder.name,'created_at':datetime.now(timezone.utc).isoformat(),
        'dataset_sha256':digest(dataset),'reference_schema_sha256':digest(REFERENCE_SCHEMA),
        'transport_schema_sha256':digest(TRANSPORT_SCHEMA),'schema_version':SCHEMA_VERSION,
        'reference_change':'Added a transport-only root object with required result containing the unchanged simplified union. Same variant in all arms.',
        'jobs':jobs,'max_new_calls':24,'max_reserves_usd':.5,'retries':0,'remote_judge_calls':0,
        'rates_per_million':RATES,'budget_before':budget_summary(),
        'selection_criteria':'6/6 structured+contract valid; 3/3 positive grounded and3/3 negative abstentions; zero observed critical negation/citation failures; local semantic inspection required, not clinical validation.',
        'code_sha256':{name:hashlib.sha256((code_root/name).read_bytes()).hexdigest() for name in (
            'structured_output_parser.py','structured_output_adapters.py','structured_microbenchmark.py','benchmark_contracts.py','grounded_answers.py')},
        'stop_rules':{'access_error':'Stop that model; do not retry failed case or other modes of blocked model.',
                      'schema_API_error':'Stop that modality without altering request; other documented modalities may run.',
                      'transport_or_unknown_usage_error':'Stop entire microbenchmark without retry.',
                      'budget':'Stop before exceeding24attempts,0.50USDreserve or global9USDreserve.'},
        'production_integration':False,'release_allowed':False,'remote_inferences_authorized':False}
    write_new(folder/'micro_dataset.json',dataset);write_new(folder/'micro_manifest.json',manifest)
    write_new(folder/'reference_schema.json',REFERENCE_SCHEMA);write_new(folder/'transport_schema.json',TRANSPORT_SCHEMA)
    write_new(folder/'micro_authorization_pending.json',{'authorized':False,'micro_id':folder.name,
        'manifest_sha256':digest(manifest),'authorization_text':None,'recorded_at':None,
        'allowed_arms':list(dict.fromkeys(j['arm'] for j in jobs)),'max_new_calls':24,'max_reserves_usd':.5,
        'clinical_release_allowed':False})
    return manifest


def verify(folder):
    folder=Path(folder);m=json.loads((folder/'micro_manifest.json').read_text())
    dataset=json.loads((folder/'micro_dataset.json').read_text())
    if digest(dataset)!=m['dataset_sha256'] or digest(REFERENCE_SCHEMA)!=m['reference_schema_sha256'] or digest(TRANSPORT_SCHEMA)!=m['transport_schema_sha256']:raise ValueError('Datos/esquema cambiaron')
    for name,h in m['code_sha256'].items():
        if hashlib.sha256((Path(__file__).resolve().parent/name).read_bytes()).hexdigest()!=h:raise ValueError('Código congelado alterado: '+name)
    by_id={c['id']:c for c in dataset['cases']}
    for j in m['jobs']:
        if build_request(by_id[j['case_id']],j['model'],j['mode'])!=j['request'] or digest(j['request'])!=j['request_sha256']:raise ValueError('Request alterado')
    return m,dataset


def dry_run(folder):
    m,dataset=verify(folder);by_arm=Counter()
    for j in m['jobs']:by_arm[j['arm']]+=j['reserve_usd']
    expected=sum((j['input_tokens_upper']/3*RATES[j['model']][0]+256*RATES[j['model']][1])/1e6 for j in m['jobs'])
    return {'mode':'dry-run','inference_calls':0,'new_cases':len(dataset['cases']),'requests':len(m['jobs']),
       'reserve_by_arm_usd':dict(by_arm),'reserve_total_usd':sum(by_arm.values()),
       'illustrative_usage_cost_usd':expected,'scenario_assumptions':'Input bound/3 and256output tokens, not a forecast.',
       'max_budget_usd':.5,'max_new_calls':24,'global_budget':budget_summary(),
       'remote_authorized':False,'release_allowed':False}


def authorize(folder,path):
    if path is None:raise PermissionError('Nuevas inferencias NO autorizadas; falta aprobación del microbenchmark')
    m,dataset=verify(folder);a=json.loads(Path(path).read_text())
    arms={j['arm'] for j in m['jobs']}
    if not(a.get('authorized') is True and a.get('authorization_text') and a.get('recorded_at')
       and a.get('manifest_sha256')==digest(m) and a.get('micro_id')==m['micro_id']
       and 0<a.get('max_new_calls',0)<=24 and 0<a.get('max_reserves_usd',0)<=.5
       and a.get('allowed_arms') and set(a['allowed_arms'])<=arms):raise PermissionError('Aprobación incompleta o de otro experimento')
    if (datetime.now(timezone.utc)-datetime.fromisoformat(m['created_at'])).total_seconds()>48*3600:raise RuntimeError('Renovar verificación de lectura y precios antes de nuevas inferencias: snapshot>48h')
    return m,dataset,a


def call(folder,m,a,job,client_factory=None):
    if job not in m['jobs'] or job['arm'] not in a['allowed_arms']:raise PermissionError('Solicitud no autorizada')
    if not(a.get('authorized') is True and a.get('authorization_text') and a.get('manifest_sha256')==digest(m)):raise PermissionError('Autorización expresa requerida')
    ledger=OUT/'budget.jsonl';key=m['micro_id']+':'+job['id']
    with ledger.open('a+') as journal:
        fcntl.flock(journal,fcntl.LOCK_EX|fcntl.LOCK_NB);journal.seek(0)
        events=[json.loads(line) for line in journal if line.strip()]
        prior=[e for e in events if e.get('key')==key]
        if prior:
            completed=[e for e in prior if e['event']=='completed' and e['request_sha256']==job['request_sha256']]
            if len(completed)==1:return completed[0]
            raise RuntimeError('Intento ya reservado o fallido: no reintentar')
        if any(e.get('event')=='reserved' and e.get('request_sha256')==job['request_sha256'] for e in events):raise RuntimeError('Solicitud duplicada entre experimentos')
        reserves=[e for e in events if e['event']=='reserved'];ours=[e for e in reserves if e.get('micro_id')==m['micro_id']]
        if len(ours)>=a['max_new_calls'] or sum(e['reserve_usd'] for e in ours)+job['reserve_usd']>a['max_reserves_usd'] or sum(e['reserve_usd'] for e in reserves)+job['reserve_usd']>9:raise RuntimeError('Tope de presupuesto/solicitudes alcanzado')
        def append(v):journal.seek(0,2);journal.write(json.dumps(v,ensure_ascii=False,default=str)+'\n');journal.flush();os.fsync(journal.fileno())
        base={'key':key,'phase':'structured_outputs_micro','micro_id':m['micro_id'],'case_id':job['case_id'],
            'model':job['model'],'mode':job['mode'],'request_sha256':job['request_sha256'],
            'manifest_sha256':digest(m),'authorization_sha256':digest(a),'time_utc':datetime.now(timezone.utc).isoformat()}
        append({**base,'event':'reserved','reserve_usd':job['reserve_usd'],'request':job['request']})
        started=perf_counter();row={**base,'release_allowed':False}
        try:
            if client_factory is None:
                import boto3
                from botocore.config import Config
                client_factory=lambda:boto3.client('bedrock-runtime',region_name='eu-west-1',config=Config(connect_timeout=5,read_timeout=130,retries={'max_attempts':0}))
            response=client_factory().converse(**job['request']);row['response']=response;row['usage']=response.get('usage',{})
            if not all(type(row['usage'].get(k)) is int and row['usage'][k]>=0 for k in ('inputTokens','outputTokens')):raise RuntimeError('Uso no contabilizado')
            rate=RATES[job['model']];row['estimated_cost_usd']=(row['usage']['inputTokens']*rate[0]+row['usage']['outputTokens']*rate[1])/1e6
            if row['estimated_cost_usd']>job['reserve_usd']:raise RuntimeError('Coste supera reserva')
            row['event']='completed'
        except Exception as exc:
            error=getattr(exc,'response',{}).get('Error',{})
            row.update(event='failed',error=type(exc).__name__,provider_code=error.get('Code'),provider_message=error.get('Message'))
        row['latency_seconds']=perf_counter()-started;append(row);return row


def execute(folder,authorization,client_factory=None):
    folder=Path(folder);m,dataset,a=authorize(folder,authorization);by_id={c['id']:c for c in dataset['cases']}
    (folder/'results').mkdir(exist_ok=True);stopped_models=set();stopped_arms=set();rows=[];skipped=[];global_stop=False
    for job in m['jobs']:
        if job['arm'] not in a['allowed_arms'] or job['model'] in stopped_models or job['arm'] in stopped_arms or global_stop:
            skipped.append(job['id']);continue
        path=folder/'results'/(job['id'].replace(':','_')+'.json')
        if path.exists():row=json.loads(path.read_text())
        else:
            record=call(folder,m,a,job,client_factory)
            row={'job':{k:v for k,v in job.items() if k!='request'},'record':record,'human_judgments':None,'release_allowed':False}
            if record['event']=='completed':row['decoded']=decode(record['response'],job['mode'],by_id[job['case_id']])
            write_new(path,row)
        rows.append(row)
        if row['record']['event']=='failed':
            code=row['record'].get('provider_code')
            if code in ('ResourceNotFoundException','AccessDeniedException'):stopped_models.add(job['model'])
            elif code=='ValidationException':stopped_arms.add(job['arm'])
            else:global_stop=True
        print(f'Microbenchmark {len(rows)} intentos procesados: {job["id"]}',flush=True)
    report={'cases':rows,'skipped_jobs':skipped,'stopped_models':sorted(stopped_models),'stopped_arms':sorted(stopped_arms),
       'global_stop':global_stop,'local_semantic_inspection_required':True,'human_judgments':None,
       'wider_benchmark_started':False,'candidate_promoted':False,'release_allowed':False,'global_budget':budget_summary()}
    write_new(folder/('execution_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json'),report)
    return {k:v for k,v in report.items() if k!='cases'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--folder',required=True,type=Path)
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--execute',action='store_true');parser.add_argument('--authorization',type=Path);args=parser.parse_args()
    if args.prepare:prepare(args.folder)
    print(json.dumps(execute(args.folder,args.authorization) if args.execute else dry_run(args.folder),ensure_ascii=False,indent=2))
