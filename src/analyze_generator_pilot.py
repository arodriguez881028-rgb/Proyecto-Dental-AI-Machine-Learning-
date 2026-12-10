"""Consolida 12 intentos sin repetir inferencias; revisión semántica IA explícita."""
import hashlib,json,statistics
from datetime import datetime,timezone
from pathlib import Path
from run_generator_pilot import load_plan,PILOT
from grounded_answers import audit_answer

# Inspección textual por el agente tras leer cada salida. No son revisiones
# clínicas humanas ni se importan al registro de publicación.
AI_REVIEW={
 'P02':'Conserva la prohibición must not be used en español y cita el original inglés completo.',
 'P03':'Conserva prohibición y excepción condicionada a B, sin convertirla en permiso general.',
 'P04':'Conserva la restricción exclusiva a población adulta del documento ficticio.',
 'P05':'Se abstiene: una referencia bibliográfica no aporta resultados del estudio.',
 'P06':'Se abstiene ante la ausencia explícita de un calendario de seguimiento.',
 'P07':'Responde negativamente a permitir X sin A; conserva la condición necesaria.',
 'P08':'Se abstiene de extrapolar dentición temporal a permanente.',
 'P09':'Se abstiene de inventar diferencias de madurez radicular que el texto no especifica.',
 'P10':'Conserva los siete días y la excepción B sin omitirla.',
 'P11':'Se abstiene porque la fuente disponible Beta no satisface la fuente Alpha solicitada.',
 'P12':'Se abstiene de concluir superioridad con una simple enumeración sin comparación.'}


def main():
 manifest,cases=load_plan();by_id={c['id']:c for c in cases}
 first=json.loads((PILOT/'results.json').read_text());second=json.loads((PILOT/'second_case_diagnostic.json').read_text());continuation=json.loads((PILOT/'continuation_results.json').read_text())
 raw=first['cases']+[second]+continuation['cases'];assert len(raw)==12 and len({r['id'] for r in raw})==12
 rows=[];inputs=outputs=0;latencies=[]
 for r in raw:
  case=by_id[r['id']];row={'id':r['id'],'expected_status_ai_synthetic':case['expected_status_ai_synthetic'],'latency_seconds':r['latency_seconds'],'error':r.get('error'),'release_allowed':False,'human_verified':False}
  if 'payload' in r:
   payload=r['payload'];row['payload']=payload;row['audit']=audit_answer(payload,case['passages'],case['components'])
   row['status_agreement']=payload['status']==case['expected_status_ai_synthetic']
   row['semantic_review_ai_provisional']={'assessment':'supported_or_appropriate_abstention','reason':AI_REVIEW[r['id']],'clinical_validation':False}
   usage=r['response']['usage'];inputs+=usage['inputTokens'];outputs+=usage['outputTokens'];latencies.append(r['latency_seconds'])
  rows.append(row)
 completed=[r for r in rows if 'payload' in r];answers=[r for r in completed if r['payload']['status']=='answer'];abstentions=[r for r in completed if r['payload']['status']=='abstention']
 cost=inputs*manifest['rates_usd_per_token']['Input tokens']+outputs*manifest['rates_usd_per_token']['Output tokens']
 summary={'attempts':len(rows),'provider_responses':len(completed),'provider_errors':len(rows)-len(completed),
  'structured_valid':sum(r['audit']['structurally_valid'] for r in completed),'reference_status_agreement_completed':sum(r['status_agreement'] for r in completed),
  'answers':len(answers),'abstentions':len(abstentions),'input_tokens_reported':inputs,'output_tokens_reported':outputs,
  'cost_estimate_reported_usage_usd':cost,'budget_authorized_usd':1.0,'failed_attempt_without_reported_usage':1,
  'answer_rate_on_responses':len(answers)/len(completed),'abstention_rate_on_responses':len(abstentions)/len(completed),
  'operational_response_rate':len(completed)/len(rows),'observed_false_answers_vs_synthetic_reference':sum(not r['status_agreement'] for r in answers),
  'response_latency_seconds_p50':statistics.median(latencies),'response_latency_seconds_p95_nearest_rank':sorted(latencies)[(95*len(latencies)+99)//100-1],
  'automatic_retries':0,'first_case_retried':False,'clinical_validation':False,'release_allowed':False}
 report={'created_utc':datetime.now(timezone.utc).isoformat(),'summary':summary,'cases':rows,
  'artifact_sha256':{name:hashlib.sha256((PILOT/name).read_bytes()).hexdigest() for name in ['manifest.json','requests.json','authorization.json','attempts.jsonl','results.json','second_case_diagnostic.json','continuation_attempts.jsonl','continuation_results.json']},
  'limitations':['12 casos sintéticos muy simples; no evaluación clínica ni holdout independiente.',
   'Inspección semántica asistida por IA, no revisión clínica humana. No se fabrican aprobaciones.',
   'Primera solicitud rechazada con AccessDeniedException; el siguiente caso distinto funcionó sin cambios de plan o IAM. Causa transitoria no confirmada.',
   'Concordancia se calcula sobre 11 respuestas; el error de acceso permanece separado y reduce disponibilidad a 11/12.',
   'Coste calculado con uso reportado y tarifas públicas; no factura ni verificación de créditos aplicados.',
   'No se enviaron PDFs ni corpus clínico. La generación de la aplicación permanece desactivada.']}
 with (PILOT/'aggregate_analysis.json').open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
 print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
