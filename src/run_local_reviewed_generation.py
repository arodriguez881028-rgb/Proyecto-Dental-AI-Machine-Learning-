"""Piloto local único sobre 13 contextos adjudicados. Sin AWS ni publicación.

Plan neutral fijado antes de inferir; no incluye respuestas/etiquetas humanas en
el prompt. No reintenta casos ni modifica guardas, etiquetas o corpus.
"""
import argparse
import hashlib
import json
import os
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
from urllib.request import Request,urlopen
from grounded_answers import MODEL_ANSWER_SCHEMA,align_model_answer,audit_answer,digest
from structured_generation import SYSTEM
from evaluate_human_references import consolidate,PACKET,OUT

PLANS={
 'D01':['Identificar el contexto clínico de R1.1.','Indicar la alternativa y su comparador conservando el grado de recomendación.'],
 'D02':['Indicar la posición documental sobre uso rutinario, con su contexto.','Indicar límites o necesidades de investigación descritos.'],
 'D03':['Identificar material y comparador de R4.','Identificar procedimientos cubiertos.','Mantener condiciones clínicas y grado de recomendación.'],
 'D05':['Indicar qué describe sobre reimplante en dentición temporal.','Recoger los motivos expuestos, distinguiendo su importancia.','Indicar seguimiento general y límites del fragmento para precisiones adicionales.'],
 'D07':['Explicar qué permite concluir la decoloración por sí sola.','Conservar la regla, su excepción y condiciones según ambos fragmentos.'],
 'D11':['Indicar condición de inicio endodóntico y contexto de madurez.','Conservar negación y equilibrio de riesgos señalado.'],
 'D12':['Indicar plazo y ámbito de aplicación.','Indicar aislamiento y precaución relacionada que consten en el fragmento.'],
 'D13':['Indicar la posición sobre uso rutinario en los supuestos descritos.','Describir indicación selectiva y su condición, sin convertir finalidad en efecto demostrado.'],
 'D16':['Responder la comparación cuantitativa solicitada únicamente si hay datos documentados para ella.'],
 'D18':['Indicar la limitación antibiótica y el contexto al que se aplica.','Conservar distinción entre tratamiento local y antibióticos sin calcular pautas.'],
 'D19':['Delimitar escenario y manifestaciones descritas.','Recoger conducta y urgencia que constan para ese escenario.','Conservar consideraciones de atención sin añadir dosis.'],
 'D22':['Respetar la organización solicitada y distinguirla de la fuente realmente aportada.'],
 'D24':['Identificar el hallazgo solicitado sin completar texto ausente con conocimiento externo.']}


def build_payload(case,components):
    system=SYSTEM.replace('Devuelve solo la herramienta submit_grounded_answer.','Devuelve únicamente el objeto JSON de respuesta indicado por el esquema.')
    system=system.replace('JSON de evidencia aprobada','JSON de fragmentos proporcionados para este experimento')
    data={'question':case['question'],'required_components':components,
          'evidence':[{k:p.get(k) for k in ('ref','source','page','text','metadata')} for p in case['passages']]}
    return {'model':'qwen3:1.7b','messages':[{'role':'system','content':system},
        {'role':'user','content':json.dumps(data,ensure_ascii=False)}],
        'format':MODEL_ANSWER_SCHEMA,'think':False,'stream':False,'keep_alive':'5m',
        'options':{'temperature':0,'seed':42,'num_ctx':8192,'num_predict':1000,'num_thread':2}}


def execute(*,execute=False,packet=PACKET,output=OUT,transport=None):
    packet,output=Path(packet),Path(output)
    manifest=json.loads((packet/'manifest.json').read_text());answers=json.loads((packet/'respuestas.json').read_text())
    refs=consolidate(manifest,answers)
    if len(refs['cases'])!=13 or set(PLANS)!={c['id'] for c in refs['cases']}:raise ValueError('Solo suite fija de13')
    jobs=[]
    for c in refs['cases']:
        components=[{'id':f'C{i}','description':description} for i,description in enumerate(PLANS[c['id']],1)]
        request=build_payload(c,components)
        if len(json.dumps(request,ensure_ascii=False).encode())>24000:raise ValueError('Entrada fuera del límite local')
        jobs.append({'id':c['id'],'review_input_sha256':c['review_input_sha256'],'question':c['question'],
            'passages':c['passages'],'components':components,'request':request,'request_sha256':digest(request),
            'expected_status_human':'answer' if c['expected_sufficient'] else 'abstention'})
    if not execute:return {'mode':'dry_run','cases':len(jobs),'local_inferences':0,'aws_calls':0}
    output.mkdir(parents=True,exist_ok=True)
    # Antes de transportar datos: ledger exclusivo y plan congelado.
    with (output/'local_generation_attempts.jsonl').open('x') as journal:
        def append(value):
            journal.write(json.dumps(value,ensure_ascii=False,default=str)+'\n');journal.flush();os.fsync(journal.fileno())
        suite={'cases':jobs,'created_utc':datetime.now(timezone.utc).isoformat(),'model':'qwen3:1.7b',
            'scope':'local_development_research_drafts_no_clinical_release','reference_sha256':digest(refs),
            'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'max_attempts':13,
            'max_output_tokens_per_attempt':1000,'max_context_tokens':8192,'retries':0,'external_transfers':0}
        with (output/'local_generation_suite.json').open('x') as f:json.dump(suite,f,ensure_ascii=False,indent=2)
        append({'event':'run_opened','suite_sha256':digest(suite),'release_allowed':False})
        if transport is None:
            # URL fija loopback: ignora bases remotas del entorno.
            with urlopen('http://localhost:11434/api/tags',timeout=5) as response:
                tags=json.load(response)
            if not any(m['name']=='qwen3:1.7b' for m in tags.get('models',[])):raise ValueError('Modelo local no instalado')
            with (output/'local_model_preflight.json').open('x') as f:json.dump(tags,f,indent=2)
            def transport(payload):
                request=Request('http://localhost:11434/api/chat',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
                with urlopen(request,timeout=60) as response:return json.load(response)
        results=[]
        for job in jobs:
            append({'event':'attempt_reserved','id':job['id'],'request_sha256':job['request_sha256']})
            started=perf_counter();row={'id':job['id'],'request_sha256':job['request_sha256'],
                'expected_status_human':job['expected_status_human'],'release_allowed':False}
            transport_failure=False
            try:
                response=transport(job['request']);row['response']=response
                row['usage']={k:response.get(k) for k in ('prompt_eval_count','eval_count','total_duration','done_reason')}
                if response.get('done_reason')!='stop':raise ValueError('Salida no completada normalmente')
                row['raw_model_payload']=json.loads(response['message']['content'])
                row['payload']=align_model_answer(row['raw_model_payload'],job['passages'])
                row['audit']=audit_answer(row['payload'],job['passages'],job['components'])
            except (OSError,TimeoutError) as exc:
                row['error']=type(exc).__name__;transport_failure=True
            except (ValueError,TypeError,KeyError) as exc:
                row['error']=type(exc).__name__;row['validation_error']=str(exc)
            row['latency_seconds']=perf_counter()-started;results.append(row);append({'event':'completed',**row})
            print(f'Local generation {len(results)}/13: {job["id"]}',flush=True)
            if transport_failure:break
    report={'cases':results,'attempts':len(results),'provider_responses':sum('response' in r for r in results),
        'structurally_valid':sum(r.get('audit',{}).get('structurally_valid',False) for r in results),
        'status_agreement_schema_aligned_only':sum(r.get('payload',{}).get('status')==r['expected_status_human'] for r in results if 'payload' in r),
        'status_denominator':sum('payload' in r for r in results),'human_output_reviews':0,
        'human_semantic_metrics':None,'aws_calls':0,'estimated_aws_cost_usd':0,'release_allowed':False,
        'note':'Nuevas inferencias locales. Contextos adjudicados por usuario; salidas aún sin revisión humana. No comparar métodos sobre subconjuntos distintos como si fueran mismo benchmark.'}
    with (output/'local_generation_results.json').open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    report=execute(execute=args.execute);print(json.dumps({k:v for k,v in report.items() if k!='cases'},ensure_ascii=False,indent=2))
