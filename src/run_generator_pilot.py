"""Piloto remoto SOLO sintético. Por defecto dry-run; exige autorización explícita.
No se usa para responder a usuarios ni acepta archivos del corpus clínico.
"""
import argparse,hashlib,json
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
from grounded_answers import align_model_answer,audit_answer
from structured_generation import TOOL_NAME
ROOT=Path(__file__).resolve().parent
PILOT=ROOT/'data/experimentos/grounded_answers_20261205/generator_pilot'


def load_plan(folder=PILOT):
    folder=Path(folder);manifest=json.loads((folder/'manifest.json').read_text());raw=(folder/'requests.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=manifest['requests_sha256']:raise ValueError('Solicitudes modificadas')
    data=json.loads(raw)
    if data.get('synthetic_only') is not True or data.get('private_documents') is not False or len(data['cases'])!=12:
        raise ValueError('Solo se permite el paquete sintético fijo de 12 casos')
    for c in data['cases']:
        if c['request']['modelId']!='eu.amazon.nova-2-lite-v1:0' or c['request']['inferenceConfig']!={'maxTokens':700,'temperature':0}:
            raise ValueError('Modelo o límites modificados')
    return manifest,data['cases']


def execute_synthetic_pilot(*,execute=False,authorization_id='',budget_usd=1.0,folder=PILOT,client_factory=None):
    folder=Path(folder);manifest,cases=load_plan(folder)
    if not execute:
        return {'mode':'dry_run','cases':len(cases),'estimated_reservation_usd':manifest['estimated_reservation_usd'],
                'authorization_required':True,'aws_calls':0}
    if not authorization_id or not 0<budget_usd<=1.0:raise ValueError('Falta autorización explícita o presupuesto permitido')
    publication=datetime.fromisoformat(manifest['pricing_publication_date'].replace('Z','+00:00'))
    if (datetime.now(timezone.utc)-publication).total_seconds()>48*3600:raise ValueError('Reverificar tarifas públicas antes de ejecutar')
    ledger=folder/'attempts.jsonl'
    if ledger.exists():raise ValueError('Ya hubo intentos; no repetir llamadas ni reintentar cargos inciertos')
    if manifest['estimated_reservation_usd']>budget_usd:raise ValueError('Reserva estimada excede presupuesto')
    rates=manifest['rates_usd_per_token'];reserved=0;observed=0;rows=[];client=None
    # Crear el ledger exclusivamente antes de construir el cliente AWS.
    with ledger.open('x') as stream:
        stream.write(json.dumps({'authorization_id':authorization_id,'budget_usd':budget_usd,'scope':'12 synthetic requests only'})+'\n')
        stream.flush()
        for c in cases:
            reserve=(len(json.dumps(c['request'],ensure_ascii=False).encode())+4096)*rates['Input tokens']+700*rates['Output tokens']
            if max(reserved,observed)+reserve>budget_usd:break
            reserved+=reserve
            stream.write(json.dumps({'id':c['id'],'event':'attempt_reserved','reserve_usd':reserve})+'\n');stream.flush()
            t=perf_counter();row={'id':c['id'],'expected_status_ai_synthetic':c['expected_status_ai_synthetic']}
            try:
                if client is None:
                    if client_factory is None:
                        import boto3
                        from botocore.config import Config
                        client_factory=lambda:boto3.client('bedrock-runtime',region_name='eu-west-1',
                            config=Config(connect_timeout=5,read_timeout=45,retries={'max_attempts':0}))
                    client=client_factory()
                response=client.converse(**c['request']);row['response']=response
                usage=response.get('usage',{})
                row['estimated_usage_cost_usd']=usage.get('inputTokens',0)*rates['Input tokens']+usage.get('outputTokens',0)*rates['Output tokens']
                observed+=row['estimated_usage_cost_usd']
                blocks=response['output']['message']['content']
                if response.get('stopReason')!='tool_use' or len(blocks)!=1 or blocks[0]['toolUse']['name']!=TOOL_NAME:raise ValueError('Formato de salida inválido o truncado')
                payload=align_model_answer(blocks[0]['toolUse']['input'],c['passages']);row['payload']=payload
                row['audit']=audit_answer(payload,c['passages'],c['components'])
                row['semantic_adjudication']='pending_manual_review_not_automatic'
            except Exception as exc:
                row['error']=type(exc).__name__
                provider_response=getattr(exc,'response',{})
                if provider_response:
                    row['provider_error']={
                        'code':provider_response.get('Error',{}).get('Code'),
                        'message':provider_response.get('Error',{}).get('Message'),
                        'request_id':provider_response.get('ResponseMetadata',{}).get('RequestId'),
                        'http_status':provider_response.get('ResponseMetadata',{}).get('HTTPStatusCode')}
                elif isinstance(exc,ValueError):
                    row['validation_error']=str(exc)

            row['latency_seconds']=perf_counter()-t;row['release_allowed']=False;rows.append(row)
            stream.write(json.dumps(row,ensure_ascii=False,default=str)+'\n');stream.flush()
            if 'error' in row:break  # Sin reintentos ante un posible cargo incierto.
    report={'calls_attempted':len(rows),'reservation_usd':reserved,'usage_cost_estimate_usd':observed,
            'budget_usd':budget_usd,'clinical_validation':False,'release_allowed':False,'cases':rows}
    with (folder/'results.json').open('x') as stream:json.dump(report,stream,ensure_ascii=False,indent=2,default=str)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');parser.add_argument('--authorization-id',default='');parser.add_argument('--budget-usd',type=float,default=1.0);args=parser.parse_args()
    report=execute_synthetic_pilot(execute=args.execute,authorization_id=args.authorization_id,budget_usd=args.budget_usd)
    print(json.dumps({k:v for k,v in report.items() if k!='cases' or not isinstance(v,list)},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
