"""Cliente experimental presupuestado; separado de autorización/publicación clínica.

Reutiliza el contrato request del juez local. El diario durable permite continuar
solo casos no intentados: nunca repite una reserva, timeout o error incierto.
"""
import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from jsonschema import Draft202012Validator
from grounded_answers import digest

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data/experimentos/bedrock_priority_20261205'


class ResearchBlocked(RuntimeError):pass


class BedrockResearchJudge:
    def __init__(self, *, phase, case_id='', folder=OUT, enabled=False, client_factory=None, suite_path=None):
        self.phase,self.case_id,self.folder,self.enabled=phase,case_id,Path(folder),enabled
        self.client_factory=client_factory;self.last_usage={};self.last_record={}
        # Una suite nueva conserva autorización y ledger globales, sin reemplazar históricos.
        self.suite_path=Path(suite_path) if suite_path is not None else None

    def assess(self,question,passages):
        """Interfaz compatible con el juez local; un resultado nunca es aprobación."""
        from semantic_evaluators import JUDGE_SYSTEM,STATUSES
        schema={'type':'object','properties':{'status':{'type':'string','enum':STATUSES}},
                'required':['status'],'additionalProperties':False}
        data={'question':question,'evidence':[{k:p.get(k) for k in ('text','source','page','metadata','possible_table')} for p in passages]}
        result=self.request([{'role':'system','content':JUDGE_SYSTEM},
            {'role':'user','content':json.dumps(data,ensure_ascii=False)}],schema,max_tokens=96)
        return {**result,'method':'nova_research_sufficiency_v1','generation_allowed':False,
                'human_adjudicated':False,'usage':self.last_usage}

    def request(self,messages,schema,max_tokens=256):
        if not self.enabled:raise ResearchBlocked('Experimental Bedrock disabled')
        a=json.loads((self.folder/'authorization.json').read_text())
        if a.get('authorization_granted') is not True or a.get('max_additional_usd')!=10 or not a.get('authorization_sha256'):
            raise ResearchBlocked('Autorización nueva ausente')
        if self.phase not in a['allowed_phases'] or not self.case_id:raise ResearchBlocked('Alcance no registrado')
        price=json.loads((self.folder/'pricing.json').read_text())
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(price['checked_at'])).total_seconds()
        if not 0<=age<48*3600:raise ResearchBlocked('Tarifas caducadas')
        availability=json.loads((self.folder/'availability.json').read_text())
        if availability.get('status')!='ACTIVE':raise ResearchBlocked('Modelo no disponible en preflight')
        rates={r['usage']:float(r['usd'])/1000 for r in price['rates'] if r['unit']=='1K tokens'}
        input_rate=rates['EU-Nova2.0Lite-input-tokens'];output_rate=rates['EU-Nova2.0Lite-output-tokens']
        if not 1<=max_tokens<=1000:raise ResearchBlocked('Límite de tokens')
        # Llamadas solo de suites manifestadas y con permiso de transferencia explícito.
        suite_path=self.suite_path or self.folder/(self.phase+'_suite.json')
        if self.suite_path is not None:
            if not suite_path.resolve().is_relative_to(self.folder.resolve()):
                raise ResearchBlocked('Suite fuera del directorio presupuestado')
        suite=json.loads(suite_path.read_text())
        if self.suite_path is not None and suite.get('phase')!=self.phase:
            raise ResearchBlocked('Fase de suite no coincide con autorización')
        selected=[c for c in suite['cases'] if c['id']==self.case_id]
        if len(selected)!=1 or selected[0].get('external_transfer_permitted') is not True:
            raise ResearchBlocked('Caso no permitido para transferencia')
        system='\n'.join(m['content'] for m in messages if m['role']=='system')
        conversation=[{'role':m['role'],'content':[{'text':m['content']}]} for m in messages if m['role']!='system']
        request={'modelId':'eu.amazon.nova-2-lite-v1:0','system':[{'text':system}], 'messages':conversation,
            'inferenceConfig':{'maxTokens':max_tokens,'temperature':0},
            'toolConfig':{'tools':[{'toolSpec':{'name':'submit_evaluation','description':'Resultado JSON de evaluación técnica.',
                'inputSchema':{'json':schema}}}],'toolChoice':{'tool':{'name':'submit_evaluation'}}}}
        # Cada suite liga la entrada exacta antes del gasto, sin enviar sus etiquetas.
        if selected[0].get('input_messages_sha256')!=digest(messages):raise ResearchBlocked('Entrada no coincide con suite autorizada')
        key=self.phase+':'+self.case_id;request_sha=digest(request)
        reservation=(len(json.dumps(request,ensure_ascii=False).encode())+8192)*input_rate+max_tokens*output_rate
        ledger=self.folder/'budget.jsonl'
        with ledger.open('a+') as journal:
            fcntl.flock(journal,fcntl.LOCK_EX|fcntl.LOCK_NB)
            journal.seek(0);events=[json.loads(line) for line in journal if line.strip()]
            prior=[r for r in events if r.get('key')==key]
            if prior:
                complete=[r for r in prior if r.get('event')=='completed' and r.get('request_sha256')==request_sha]
                if len(complete)==1:
                    self.last_record=complete[0];self.last_usage=complete[0].get('usage',{});return complete[0]['payload']
                raise ResearchBlocked('Intento ya reservado o fallido: no reintentar')
            if any(r.get('event')=='reserved' and r.get('request_sha256')==request_sha for r in events):
                raise ResearchBlocked('Solicitud duplicada entre suites')
            reserves=[r for r in events if r.get('event')=='reserved']
            if len(reserves)>=a['max_attempts'] or sum(r['reserve_usd'] for r in reserves)+reservation>9:
                raise ResearchBlocked('Presupuesto con margen de seguridad o intentos agotado')
            def append(value):
                journal.seek(0,2);journal.write(json.dumps(value,ensure_ascii=False,default=str)+'\n');journal.flush();os.fsync(journal.fileno())
            base={'key':key,'phase':self.phase,'case_id':self.case_id,'request_sha256':request_sha,
                'suite_sha256':digest(suite),'authorization_sha256':a['authorization_sha256'],
                'code_sha256':digest(Path(__file__).read_text()),'time_utc':datetime.now(timezone.utc).isoformat()}
            append({**base,'event':'reserved','reserve_usd':reservation,'request':request})
            start=perf_counter();record={**base,'release_allowed':False}
            try:
                if self.client_factory is None:
                    import boto3
                    from botocore.config import Config
                    self.client_factory=lambda:boto3.client('bedrock-runtime',region_name='eu-west-1',
                        config=Config(connect_timeout=5,read_timeout=45,retries={'max_attempts':0}))
                response=self.client_factory().converse(**request);record['response']=response
                record['request_id']=response.get('ResponseMetadata',{}).get('RequestId')
                usage=response.get('usage',{});record['usage']=usage
                if not all(type(usage.get(k)) is int and usage[k]>=0 for k in ('inputTokens','outputTokens')):
                    raise ValueError('Uso no contabilizado: detener')
                record['estimated_cost_usd']=usage['inputTokens']*input_rate+usage['outputTokens']*output_rate
                blocks=response['output']['message']['content']
                if response.get('stopReason')!='tool_use' or len(blocks)!=1 or blocks[0]['toolUse']['name']!='submit_evaluation':
                    raise ValueError('Salida truncada o inválida')
                payload=blocks[0]['toolUse']['input']
                Draft202012Validator(schema).validate(payload)
                if record['estimated_cost_usd']>reservation:raise ValueError('Coste excede reserva: detener')
                record.update(event='completed',payload=payload)
            except Exception as exc:
                record.update(event='failed',error=type(exc).__name__)
                provider=getattr(exc,'response',{})
                if provider:record['provider_error']={'code':provider.get('Error',{}).get('Code'),
                    'message':provider.get('Error',{}).get('Message'),'request_id':provider.get('ResponseMetadata',{}).get('RequestId')}
                record['latency_seconds']=perf_counter()-start;append(record);self.last_record=record
                raise ResearchBlocked('Intento fallido registrado sin reintento: '+type(exc).__name__) from exc
            record['latency_seconds']=perf_counter()-start;append(record)
            self.last_record=record;self.last_usage=record['usage'];return record['payload']


def budget_summary(folder=OUT):
    path=Path(folder)/'budget.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    reserved=[r for r in rows if r.get('event')=='reserved'];completed=[r for r in rows if r.get('event')=='completed'];failed=[r for r in rows if r.get('event')=='failed']
    cost=sum(r.get('estimated_cost_usd',0) for r in completed+failed)
    return {'additional_authorized_usd':10,'safety_margin_usd':1,'attempts':len(reserved),'completed':len(completed),
        'failed':len(failed),'pending_uncertain':len(reserved)-len(completed)-len(failed),
        'estimated_reported_usage_cost_usd':cost,'reserved_upper_estimate_usd':sum(r['reserve_usd'] for r in reserved),
        'remaining_after_reservations_and_safety_usd':9-sum(r['reserve_usd'] for r in reserved),
        'input_tokens':sum(r.get('usage',{}).get('inputTokens',0) for r in completed+failed),
        'output_tokens':sum(r.get('usage',{}).get('outputTokens',0) for r in completed+failed),
        'unknown_usage_attempts':sum('usage' not in r for r in failed)+len(reserved)-len(completed)-len(failed),
        'previous_synthetic_pilot_estimate_usd':.0098648,'clinical_release_allowed':False}
