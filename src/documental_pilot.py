"""Segundo piloto documental: preparación local; ejecución apagada por defecto.

El alcance es evaluación aislada del generador, nunca publicación clínica.
Un ledger exclusivo impide reiniciar un paquete, incluso tras caída incierta.
"""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from bedrock_adapter import BedrockConfig
from grounded_answers import align_model_answer, audit_answer, digest, passage_fingerprint
from structured_generation import TOOL_NAME, build_request

ROOT = Path(__file__).resolve().parent
DEFAULT_FOLDER = ROOT / 'data/documental_evaluation_v1'
CODE_FILES = ('documental_pilot.py', 'structured_generation.py', 'grounded_answers.py',
              'bedrock_adapter.py', 'generation_guard.py', 'semantic_sufficiency.py', 'documental_metrics.py')


def code_hashes():
    return {f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in CODE_FILES}


def reserve(request, rates):
    # Cota conservadora por bytes UTF-8 + margen; no es una garantía de factura AWS.
    return ((len(json.dumps(request, ensure_ascii=False).encode()) + 8192) * rates['input']
            + request['inferenceConfig']['maxTokens'] * rates['output'])


def prepare(folder=DEFAULT_FOLDER):
    folder = Path(folder); manifest = json.loads((folder/'manifest.json').read_text())
    config = BedrockConfig(max_tokens=1000)
    cases = [{'id': c['id'], 'request': build_request(c['question'], c['passages'], c['components'], config),
              'passage_sha256': [passage_fingerprint(p) for p in c['passages']]}
             for c in manifest['cases']]
    # Snapshot histórico, pendiente reverificar antes de cualquier nuevo gasto.
    rates = {'input': .000000374, 'output': .000003157}
    auth = {'schema_version': 1, 'purpose': 'isolated_documentary_generator_evaluation_no_clinical_release',
        'provider': 'AWS Bedrock', 'region': config.region, 'model_id': config.model_id,
        'routing_notice': 'Perfil EU de inferencia entre regiones: revisar destinos y condiciones del proveedor antes de autorizar.',
        'manifest_sha256': digest(manifest), 'requests_sha256': digest(cases), 'code_sha256': code_hashes(),
        'requests_file': 'requests.json', 'max_attempts': len(cases), 'max_output_tokens': 1000,
        'budget_ceiling_usd': 1.0, 'rates_usd_per_token': rates,
        'estimated_reservation_usd': sum(reserve(c['request'], rates) for c in cases),
        'pricing_checked_at': None, 'pricing_verified': False,
        'pricing_source': 'https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/eu-west-1/index.json',
        'pricing_note': 'Tarifas históricas del piloto sintético; propuesta, no precio actual certificado ni límite duro del proveedor.',
        'authorization_granted': False, 'authorization_id': '', 'authorized_by': '', 'authorized_at': '',
        'external_transfer_authorized': False,
        'source_reviews': {name: {'pdf_sha256': s['pdf_sha256'], 'origin_verified': False,
            'editorial_fidelity_verified': False, 'permission_to_transfer': False, 'reviewer': '',
            'reviewed_at': '', 'rationale': ''} for name, s in manifest['sources'].items()},
        'case_reviews': {c['id']: {'reference_annotation_reviewed': False, 'context_sufficiency_adjudicated': False,
            'evidence_reviewed': False, 'reviewer': '', 'reviewed_at': '', 'rationale': ''} for c in manifest['cases']},
        'feature_enabled': False, 'retry_attempts': 0, 'release_allowed': False}
    for name, value in (('requests.json', cases), ('authorization_proposal.json', auth)):
        with (folder/name).open('x') as f: json.dump(value, f, ensure_ascii=False, indent=2)
    return auth


def preflight(folder=DEFAULT_FOLDER, authorization_file='authorization_proposal.json'):
    folder = Path(folder); manifest = json.loads((folder/'manifest.json').read_text())
    cases = json.loads((folder/'requests.json').read_text())
    a = json.loads((folder/authorization_file).read_text()); blockers = []
    def check(ok, text):
        if not ok: blockers.append(text)
    check(a.get('manifest_sha256') == digest(manifest), 'manifest_changed')
    check(a.get('requests_sha256') == digest(cases), 'requests_changed')
    check(a.get('code_sha256') == code_hashes(), 'code_changed')
    check(a.get('purpose') == 'isolated_documentary_generator_evaluation_no_clinical_release', 'purpose_changed')
    check(a.get('provider') == 'AWS Bedrock' and a.get('region') == 'eu-west-1'
          and a.get('model_id') == 'eu.amazon.nova-2-lite-v1:0', 'provider_scope_changed')
    check(type(a.get('max_attempts')) is int and 0 < a['max_attempts'] <= min(30, len(cases)), 'attempt_limit_invalid')
    check(type(a.get('max_output_tokens')) is int and 0 < a['max_output_tokens'] <= 1000, 'token_limit_invalid')
    check(isinstance(a.get('budget_ceiling_usd'), (int, float)) and 0 < a['budget_ceiling_usd'] <= 1, 'budget_invalid')
    check(a.get('retry_attempts') == 0 and a.get('release_allowed') is False, 'safety_scope_changed')
    check(a.get('authorization_granted') is True and all(a.get(k) for k in ('authorization_id','authorized_by','authorized_at')), 'new_explicit_authorization_pending')
    check(a.get('feature_enabled') is True, 'feature_disabled')
    check(a.get('external_transfer_authorized') is True, 'external_transfer_pending')
    try:
        age = (datetime.now(timezone.utc)-datetime.fromisoformat(str(a.get('pricing_checked_at') or '').replace('Z','+00:00'))).total_seconds()
        check(a.get('pricing_verified') is True and 0 <= age < 48*3600, 'pricing_stale_or_unverified')
    except (ValueError, TypeError, KeyError): blockers.append('pricing_stale_or_unverified')
    rates = a.get('rates_usd_per_token', {})
    check(all(type(rates.get(k)) in (int,float) and rates[k] > 0 for k in ('input','output')), 'rates_invalid')
    expected_cases = manifest['cases']
    check(len(cases) == len(expected_cases) and len({c['id'] for c in cases}) == len(cases), 'case_identity_changed')
    config = BedrockConfig(max_tokens=a.get('max_output_tokens', 1000))
    for c, planned in zip(expected_cases, cases):
        check(c['id'] == planned['id'] and planned['request'] == build_request(c['question'],c['passages'],c['components'],config), 'request_not_bound_to_case:'+c['id'])
        check(planned.get('passage_sha256') == [passage_fingerprint(p) for p in c['passages']], 'passage_changed:'+c['id'])
        r = a.get('case_reviews', {}).get(c['id'], {})
        check(all(r.get(k) is True for k in ('reference_annotation_reviewed','context_sufficiency_adjudicated','evidence_reviewed'))
              and all(r.get(k) for k in ('reviewer','reviewed_at','rationale')), 'documentary_review_pending:'+c['id'])
    for name, source in manifest['sources'].items():
        r = a.get('source_reviews', {}).get(name, {}); pdf = ROOT/'data/protocolos'/name
        check(pdf.is_file() and hashlib.sha256(pdf.read_bytes()).hexdigest() == source['pdf_sha256'], 'pdf_changed:'+name)
        check(r.get('pdf_sha256') == source['pdf_sha256'] and all(r.get(k) is True for k in ('origin_verified','editorial_fidelity_verified','permission_to_transfer'))
              and all(r.get(k) for k in ('reviewer','reviewed_at','rationale')), 'source_review_pending:'+name)
    return {'ready': not blockers, 'blockers': blockers, 'aws_calls': 0}, manifest, cases, a


def execute(folder=DEFAULT_FOLDER, *, enabled=False, authorization_file='authorization_proposal.json', client_factory=None):
    folder = Path(folder); state, manifest, cases, a = preflight(folder, authorization_file)
    if not enabled: return {**state, 'mode': 'dry_run', 'attempted': 0}
    if not state['ready']: raise ValueError('Preflight bloqueado: '+', '.join(state['blockers']))
    rates = a['rates_usd_per_token']; reserved = observed = 0.; rows = []; client = None
    # Exclusión mutua durable: nunca borrar este ledger para reintentar un cargo incierto.
    with (folder/'attempts.jsonl').open('x') as stream:
        def append(value):
            stream.write(json.dumps(value,ensure_ascii=False,default=str)+'\n');stream.flush();os.fsync(stream.fileno())
        append({'event':'run_opened','authorization_sha256':digest(a),'manifest_sha256':digest(manifest),
                'code_sha256':code_hashes(),'opened_at':datetime.now(timezone.utc).isoformat()})
        for c in cases[:a['max_attempts']]:
            reservation = reserve(c['request'], rates)
            if max(reserved, observed)+reservation > a['budget_ceiling_usd']:
                append({'event':'budget_stop','id':c['id'],'reserved_usd':reserved});break
            reserved += reservation
            append({'event':'attempt_reserved','id':c['id'],'request_sha256':digest(c['request']), 'reserve_usd':reservation})
            started = perf_counter();row = {'id':c['id'],'release_allowed':False,'data_origin':'remote_documentary_evaluation'}
            try:
                if client is None:
                    if client_factory is None:
                        import boto3
                        from botocore.config import Config
                        client_factory = lambda:boto3.client('bedrock-runtime',region_name=a['region'],
                            config=Config(connect_timeout=5,read_timeout=45,retries={'max_attempts':0}))
                    client = client_factory()
                response = client.converse(**c['request']);row['response'] = response
                row['request_id'] = response.get('ResponseMetadata',{}).get('RequestId')
                usage = response.get('usage', {});row['usage'] = usage
                if not all(type(usage.get(k)) is int and usage[k]>=0 for k in ('inputTokens','outputTokens')):
                    raise ValueError('Uso desconocido: detener gasto conservando respuesta')
                row['estimated_usage_cost_usd'] = usage['inputTokens']*rates['input']+usage['outputTokens']*rates['output']
                observed += row['estimated_usage_cost_usd']
                blocks = response['output']['message']['content']
                if response.get('stopReason')!='tool_use' or len(blocks)!=1 or blocks[0]['toolUse']['name']!=TOOL_NAME:
                    raise ValueError('Salida inválida o truncada')
                case = next(x for x in manifest['cases'] if x['id']==c['id'])
                row['payload'] = align_model_answer(blocks[0]['toolUse']['input'], case['passages'])
                row['audit'] = audit_answer(row['payload'], case['passages'], case['components'])
                if not row['audit']['structurally_valid']: raise ValueError('Auditoría estructural fallida')
                if observed > reserved: raise ValueError('Coste observado excede reserva: revisar tarifa/cota')
            except Exception as exc:
                row['error'] = type(exc).__name__
                provider = getattr(exc,'response',{})
                if provider:row['provider_error'] = {'code':provider.get('Error',{}).get('Code'),
                    'message':provider.get('Error',{}).get('Message'), 'request_id':provider.get('ResponseMetadata',{}).get('RequestId'),
                    'http_status':provider.get('ResponseMetadata',{}).get('HTTPStatusCode')}
                elif isinstance(exc, ValueError):row['validation_error'] = str(exc)
            row['latency_seconds'] = perf_counter()-started;rows.append(row);append(row)
            if row.get('error'):break
    report = {'attempted':len(rows),'reservation_usd':reserved,'estimated_cost_usd':observed,
              'release_allowed':False,'cases':rows}
    with (folder/'results.json').open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2,default=str)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--folder',type=Path,default=DEFAULT_FOLDER)
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--execute',action='store_true')
    parser.add_argument('--authorization-file',default='authorization_proposal.json');args=parser.parse_args()
    if args.prepare:result=prepare(args.folder)
    else:result=execute(args.folder,enabled=args.execute and os.getenv('DENTAL_DOCUMENTAL_PILOT_ENABLED','false').lower()=='true',authorization_file=args.authorization_file)
    print(json.dumps({k:v for k,v in result.items() if k not in ('cases','case_reviews','source_reviews')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
