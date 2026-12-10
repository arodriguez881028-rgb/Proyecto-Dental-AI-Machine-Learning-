"""Reproduce juicios IA explícitos de salidas exactas ya inspeccionadas; no es juez automático.
No aplica estas decisiones a nuevos outputs: exige hashes congelados.
"""
import json,copy
from pathlib import Path
from datetime import datetime,timezone
from grounded_answers import digest
from documental_metrics import evaluate
from bedrock_research import OUT,ROOT
base={f'CC{i:02}':c for i,c in enumerate(json.loads((ROOT/'data/documental_evaluation_v1/manifest.json').read_text())['cases'][:3],1)}
bindings=json.loads((OUT/'AI_review_payload_bindings.json').read_text())
ledger={r['key']:r for r in [json.loads(l) for l in (OUT/'budget.jsonl').read_text().splitlines()] if r['event']=='completed'}
for phase in ('P2_generation','P2_generation_neutral'):
 suite=json.loads((OUT/(phase+'_suite.json')).read_text());m={'cases':[],'scope':'licensed_primary_HTML_development_AI_provisional_not_clinical'}
 for c in suite['cases']:
  ref=base[c['id'].removesuffix('N')];negative=c['id'].endswith('N')
  m['cases'].append({'id':c['id'],'question':c['question'],'passages':c['passages'],'components':c['components'],
   'expected_status':c['expected_status_ai'],'requested_organization':None,
   'allowed_claims':[] if negative else copy.deepcopy(ref['allowed_claims']),
   'preserve_negations':[] if negative else ref['preserve_negations'],
   'preserve_conditions_and_exceptions':[] if negative else ref['preserve_conditions_and_exceptions']})
 for case in m['cases']:
  text=case['passages'][0]['text']
  for fact in case['allowed_claims']:
   fact['supporting_spans']=[{'ref':'F1','start_char':0,'end_char':len(text),'quote':text}]
 judgments=[];results=[]
 for line in (OUT/(phase+'_results.jsonl')).read_text().splitlines():
  row=json.loads(line);c=next(c for c in m['cases'] if c['id']==row['id']);record=ledger[phase+':'+c['id']]
  payload=row.get('payload');results.append({'id':c['id'],'payload':payload,'response':record['response'],
   'usage':record['usage'],'estimated_usage_cost_usd':record['estimated_cost_usd'],'latency_seconds':record['latency_seconds']})
  if payload is None:continue
  if digest(payload)!=bindings[phase][c['id']]:raise ValueError('Salida distinta de la inspeccionada: adjudicación inválida')
  claimjudgments={}
  for claim in payload['claims']:
   claimjudgments[claim['id']]={'relation':'supported','relevant':True,'supported_by_citations':True,
    'citation_links':{str(i):True for i in range(len(claim['evidence']))},'translation_faithful':True}
  facts={}
  for fact in c['allowed_claims']:
   # Explicit AI inspection of these fixed outputs, not a lexical entailment rule.
   covered=True
   if c['id']=='CC01' and fact['id']=='R2':covered=False
   if phase.endswith('neutral') and c['id']=='CC03':covered=False # comparator absent
   facts[fact['id']]=covered
  j={'authority':'ai_assisted','case_id':c['id'],'manifest_sha256':digest(m),'payload_sha256':digest(payload),
   'reviewer':'Codex GPT source/output inspection; not Nova validator and not human','reviewed_at':datetime.now(timezone.utc).isoformat(),
   'rationale':'Inspección de texto fuente y salida exacta: afirmaciones emitidas apoyadas, pero CC01 omite alternativa y CC03 neutral omite comparador. CC02 no explicita en español dentición/síntomas del contexto; se marca preservación condicional fallida. No se convierte cita literal en entailment automático. dentín en CC02 neutral es forma defectuosa; sentido reconocible, no evaluación general de calidad lingüística.',
   'claims':claimjudgments,'reference_facts_covered':facts,
   'preserve_negations':{str(i):True for i in range(len(c['preserve_negations']))},
   'preserve_conditions_and_exceptions':{str(i):c['id'] not in ('CC01','CC02') for i in range(len(c['preserve_conditions_and_exceptions']))}}
  judgments.append(j)
 report=evaluate(m,results,judgments)
 report['limitations']=['Seis casos por variante, tres textos fuente, no muestras independientes ni validación clínica.',
  'Completeness considera solo casos con expectativa answer; abstenciones correctas no se penalizan por no redactar hechos.',
  'Variante inicial incluye afirmaciones esperadas en descripciones del plan: resultado muy guiado.',
  'Motivos de abstención son texto libre y no tienen auditoría exhaustiva de afirmaciones internas.',
  'Juicios semánticos GPT provisionales, no humanos. Condiciones omitidas se registran aunque afirmaciones parciales estén apoyadas.']
 for suffix,value in [('evaluation_manifest',m),('semantic_judgments_AI',judgments),('metrics',report)]:
  with (OUT/(phase+'_'+suffix+'.json')).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2)
 print(phase,'complete',report['semantic']['ai_assisted']['answer_completeness'],'conditional',report['semantic']['ai_assisted']['conditional_preservation'])
