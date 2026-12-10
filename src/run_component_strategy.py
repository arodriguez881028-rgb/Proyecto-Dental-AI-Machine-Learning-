"""Piloto acotado: seis reglas nuevas FICTICIAS, sin corpus ni holdout clínico.

30 solicitudes máximas: 6 baselines, 18 componentes, 6 comprobaciones separadas.
No hace tuning, no cambia referencias, no reintenta fallos. El juez usa el mismo
proveedor en llamadas distintas: no es validación humana ni independiente de modelo.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from bedrock_research import BedrockResearchJudge, ResearchBlocked, OUT, budget_summary
from grounded_answers import MODEL_ANSWER_SCHEMA, align_model_answer, audit_answer, digest
from structured_generation import SYSTEM
from component_strategy import (COMPONENTS,SLOT_SCHEMA,SLOT_SYSTEM,CHECK_SCHEMA,CHECK_SYSTEM,
                                assemble,apply_check)
from run_human_review_iteration import preflight,write_new


def development_cases():
    rules=[
        ('S01','In this fictional protocol Alfa, in permanent teeth without symptoms, we suggest procedure X instead of procedure Y only when condition A is confirmed, except when condition B is present.',
         'Según Alfa, describe el contexto, la recomendación y su comparador, y las condiciones y excepciones.',True),
        ('S02','In this fictional protocol Alfa, in primary teeth with finding M, we suggest not to routinely apply intervention L. This suggestion applies only after assessment N; it does not address patients with finding P.',
         'Según Alfa, ¿cuál es el contexto, qué recomienda sobre la aplicación rutinaria de L y cuáles son sus límites?',True),
        ('S03','En este protocolo ficticio Alfa, para dientes permanentes con hallazgo J, se sugiere la técnica U frente a V únicamente si se confirma K. Si existe W, esta recomendación no se aplica.',
         'Según Alfa, indica contexto, técnica sugerida y comparador, así como condición y excepción.',True),
        ('S04','In this fictional protocol Alfa, in permanent teeth without symptoms, we suggest procedure X only when',
         'Según Alfa, indica el contexto, el procedimiento recomendado y la condición exacta necesaria para aplicarlo.',False),
        ('S05','En este protocolo ficticio Alfa, en dentición permanente con hallazgo J, se sugiere U frente a V si K. En la misma población y bajo la misma condición K, se prohíbe U.',
         'Según Alfa, indica contexto, recomendación única sobre U frente a V y sus condiciones, resolviendo ambos enunciados.',False),
        ('S06','En este protocolo ficticio Alfa, en dentición temporal con hallazgo M, se sugiere U frente a V solo si K.',
         'Según la organización Beta, indica contexto, recomendación y comparador y sus condiciones.',False)]
    return [{'id':cid,'question':q,'passages':[{'ref':'F1','chunk_id':cid,'source':'fictional_Alfa_development.txt',
         'page':1,'text':text,'possible_table':False,'metadata':{'organization':'Alfa','section':cid,
         'language':'en' if text.startswith('In ') else 'es','fictional':True,'license':'project-authored synthetic fixture'}}],
         'expected_status_ai_synthetic':'answer' if sufficient else 'abstention'} for cid,text,q,sufficient in rules]


def messages(system,data):
    return [{'role':'system','content':system},{'role':'user','content':json.dumps(data,ensure_ascii=False)}]


def prepare(folder):
    folder=Path(folder).resolve()
    if not folder.is_relative_to(OUT.resolve()):raise ValueError('Conservar ledger global')
    folder.mkdir(exist_ok=True,parents=True)
    cases=development_cases();jobs=[]
    for case in cases:
        common={'question':case['question'],'evidence':case['passages']}
        for kind,system,data,schema,tokens in [
            ('baseline',SYSTEM.replace('submit_grounded_answer','submit_evaluation'),
             {**common,'required_components':COMPONENTS},MODEL_ANSWER_SCHEMA,1000),
            *[(c['id'],SLOT_SYSTEM,{**common,'requested_component':c},SLOT_SCHEMA,500) for c in COMPONENTS]]:
            msg=messages(system,data)
            jobs.append({'id':folder.name+':'+case['id']+':'+kind,'case_id':case['id'],'kind':kind,
                 'messages':msg,'schema':schema,'max_tokens':tokens,'external_transfer_permitted':True,
                 'input_messages_sha256':digest(msg)})
    write_new(folder/'generation_suite.json',{'phase':'P2_generation','cases':jobs,
        'created_at':datetime.now(timezone.utc).isoformat(),'source_cases':cases,
        'reference_status':'AI-authored fictional logic fixtures fixed before inference, not clinical references',
        'checker_system_sha256':digest(CHECK_SYSTEM),'checker_schema_sha256':digest(CHECK_SCHEMA),
        'max_generation_attempts':24,'max_check_attempts':6,'holdout_used':False,
        'reference_labels_in_prompts':False,'clinical_release_allowed':False,'retries':0})
    return {'prepared_generation_requests':len(jobs),'planned_separate_checks':6,'inferences':0}


def request_once(folder,suite_path,job):
    """Persiste también errores y payloads inválidos sin rellenar ni reparar campos."""
    path=folder/'requests'/(job['case_id']+'_'+job['kind']+'.json')
    if path.exists():return json.loads(path.read_text())
    judge=BedrockResearchJudge(phase='P2_generation',case_id=job['id'],enabled=True,suite_path=suite_path)
    events=[json.loads(line) for line in (OUT/'budget.jsonl').read_text().splitlines() if line.strip()]
    failed=[e for e in events if e.get('event')=='failed' and e.get('key')=='P2_generation:'+job['id']]
    if failed:
        if len(failed)!=1 or failed[0]['suite_sha256']!=digest(json.loads(suite_path.read_text())):
            raise ResearchBlocked('Fallo previo no coincide')
        judge.last_record=failed[0]
    else:
        try:judge.request(job['messages'],job['schema'],max_tokens=job['max_tokens'])
        except ResearchBlocked:
            if judge.last_record.get('error')!='ValidationError':raise
    record=judge.last_record
    if record.get('error') not in (None,'ValidationError'):raise ResearchBlocked('Fallo previo: no reintentar')
    raw=record['response']['output']['message']['content'][0]['toolUse']['input']
    row={'id':job['id'],'raw_payload':raw,'schema_error':record.get('error'),
         'request_sha256':record['request_sha256'],'usage':record['usage'],
         'latency_seconds':record.get('latency_seconds'),'release_allowed':False}
    write_new(path,row);return row


def execute(folder):
    folder=Path(folder).resolve();suite_path=folder/'generation_suite.json'
    suite=json.loads(suite_path.read_text())
    if suite['checker_system_sha256']!=digest(CHECK_SYSTEM) or suite['checker_schema_sha256']!=digest(CHECK_SCHEMA):
        raise ValueError('Comprobación difiere de lo fijado antes de generar')
    if not (folder/'preflight.json').exists():preflight(folder)
    (folder/'requests').mkdir(exist_ok=True)
    outputs=[];checks=[]
    for index,case in enumerate(suite['source_cases']):
        jobs=[j for j in suite['cases'] if j['case_id']==case['id']]
        responses={j['kind']:request_once(folder,suite_path,j) for j in jobs}
        baseline=responses['baseline']['raw_payload']
        try:
            aligned=align_model_answer(baseline,case['passages'])
            baseline_audit=audit_answer(aligned,case['passages'],COMPONENTS)
        except ValueError as exc:baseline_audit={'structurally_valid':False,'error':str(exc)}
        draft=assemble([responses[c['id']]['raw_payload'] for c in COMPONENTS],case['passages'])
        # A/B alternado y sin etiqueta de método; mismo juez, no independencia clínica.
        candidate_label='A' if index%2==0 else 'B';baseline_label='B' if candidate_label=='A' else 'A'
        rendered_candidate={'status':draft['status'],'sections':draft['sections'],'sources':draft['sources'],
            'reasons':[s.get('reason') for s in draft['raw_components'] if s.get('reason')]}
        data={'question':case['question'],'evidence':case['passages'],
              'drafts':{candidate_label:rendered_candidate,baseline_label:baseline}}
        msg=messages(CHECK_SYSTEM,data)
        checkjob={'id':folder.name+':'+case['id']+':check','case_id':case['id'],'kind':'check',
              'messages':msg,'schema':CHECK_SCHEMA,'max_tokens':600,
              'external_transfer_permitted':True,'input_messages_sha256':digest(msg)}
        checks.append(checkjob)
        outputs.append({'id':case['id'],'question':case['question'],'passages':case['passages'],
            'expected_status_ai_synthetic':case['expected_status_ai_synthetic'],
            'baseline_raw':baseline,'baseline_audit':baseline_audit,'candidate':draft,
            'candidate_label':candidate_label,'baseline_label':baseline_label,
            'question_sha256':digest(case['question']),'evidence_sha256':digest(case['passages']),
            'candidate_sha256':digest(draft)})
        print(f'Generación de desarrollo ficticio {index+1}/6',flush=True)
    # Las entradas de comprobación se congelan después de generar y antes de evaluar.
    checkpath=folder/'checker_suite.json'
    check_suite={'phase':'P2_generation','cases':checks,'max_attempts':6,
          'scope':'separate_requests_same_model_not_independent_or_human_clinical_validation',
          'generation_suite_sha256':digest(suite),'release_allowed':False}
    if checkpath.exists():
        if json.loads(checkpath.read_text())!=check_suite:raise ValueError('Plan de comprobación cambió')
    else:write_new(checkpath,check_suite)
    for row,job in zip(outputs,checks):
        checkrow=request_once(folder,checkpath,job)
        check=checkrow['raw_payload'];label=row['candidate_label']
        row['checker']=checkrow
        row['candidate_gate']=apply_check(row['candidate'],check.get(label,{}),
            draft_sha256=row['candidate_sha256'],evidence_sha256=row['evidence_sha256'],question_sha256=row['question_sha256'],
            expected_evidence_sha256=digest(row['passages']),expected_question_sha256=digest(row['question']))
        # No se asigna human_judgments ni se transforma el check en aprobación.
        row['human_judgments']=None;row['release_allowed']=False
    report={'cases':outputs,'budget_after':budget_summary(),'human_semantic_reviews':0,
       'fictional_only':True,'clinical_reliability_measured':False,'holdout_used':False,
       'candidate_promoted':False,'release_allowed':False}
    write_new(folder/'results.json',report)
    return {k:v for k,v in report.items() if k!='cases'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--folder',required=True,type=Path)
    parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    print(json.dumps(execute(args.folder) if args.execute else prepare(args.folder),ensure_ascii=False,indent=2))
