"""Contrato de respuesta ES y trazabilidad por afirmación, independiente del LLM.

La validación estructural no demuestra entailment. Publicar requiere además el
Guard y revisión humana de paráfrasis/traducciones ligada al contenido exacto.
"""
import hashlib
import json
from jsonschema import Draft202012Validator
from generation_guard import decide_generation

SPAN_SCHEMA={'type':'object','additionalProperties':False,'required':['ref','start_char','end_char','quote'],
             'properties':{'ref':{'type':'string','pattern':'^F[1-9][0-9]*$'},'start_char':{'type':'integer','minimum':0},
                           'end_char':{'type':'integer','minimum':1},'quote':{'type':'string','minLength':1,'maxLength':5000}}}
ANSWER_SCHEMA={'type':'object','additionalProperties':False,'required':['status','language','claims','abstention_reason'],
              'properties':{'status':{'enum':['answer','abstention']},'language':{'const':'es'},
                  'claims':{'type':'array','maxItems':20,'items':{'type':'object','additionalProperties':False,
                     'required':['id','text_es','component_ids','evidence'],
                     'properties':{'id':{'type':'string','minLength':1,'maxLength':40},'text_es':{'type':'string','minLength':1,'maxLength':2000},
                         'component_ids':{'type':'array','minItems':1,'uniqueItems':True,'items':{'type':'string','minLength':1}},
                         'evidence':{'type':'array','minItems':1,'maxItems':5,'items':SPAN_SCHEMA}}}},
                  'abstention_reason':{'type':['string','null'],'maxLength':1000}}}


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def component_plan_digest(components):
    return digest(components)


def passage_fingerprint(p):
    # No incluye scores, referencia de ranking o la validación dinámica. Incluye
    # todos los metadatos de origen para invalidar revisiones si cambian.
    return digest({k:p.get(k) for k in ('chunk_id','source','page','text','possible_table')} | {
        'metadata':p.get('metadata') or {},'stored_chunk_metadata':p.get('stored_chunk_metadata') or {}})


def claim_fingerprint(claim, passages):
    by_ref={p['ref']:p for p in passages}
    bound={claim_span['ref']:passage_fingerprint(by_ref[claim_span['ref']]) for claim_span in claim['evidence']}
    return digest({'claim':claim,'evidence':bound})


def audit_answer(payload, passages, components):
    errors=[]
    schema_errors=list(Draft202012Validator(ANSWER_SCHEMA).iter_errors(payload))
    if schema_errors:
        return {'structurally_valid':False,'errors':['Esquema de respuesta inválido'],'coverage':None,'generation_allowed':False}
    if (not isinstance(components,list) or not components or
        any(not isinstance(c,dict) or not isinstance(c.get('id'),str) or not c['id'].strip() or
            not isinstance(c.get('description'),str) or not c['description'].strip() for c in components)):
        return {'structurally_valid':False,'errors':['Plan de componentes inválido'],'coverage':None,'generation_allowed':False}
    required={c['id'] for c in components}
    if len(required)!=len(components):errors.append('Componentes duplicados')
    by_ref={p.get('ref'):p for p in passages}
    if len(by_ref)!=len(passages) or any(not p.get('chunk_id') or not isinstance(p.get('text'),str) for p in passages):
        errors.append('Evidencias ausentes, duplicadas o sin identidad')
    if payload['status']=='abstention':
        if payload['claims'] or not payload['abstention_reason']:errors.append('Abstención con afirmaciones o sin motivo')
        return {'structurally_valid':not errors,'errors':errors,'coverage':0.0,'generation_allowed':False}
    if payload['abstention_reason'] is not None:errors.append('Respuesta con motivo de abstención inesperado')
    if not payload['claims']:errors.append('Respuesta sin afirmaciones')
    seen=set();covered=set()
    for claim in payload['claims']:
        if claim['id'] in seen:errors.append('Identificadores de afirmación duplicados')
        seen.add(claim['id']);covered.update(claim['component_ids'])
        if not set(claim['component_ids'])<=required:errors.append('Componente no solicitado')
        if not claim['text_es'].strip():errors.append('Afirmación vacía')
        for span in claim['evidence']:
            p=by_ref.get(span['ref'])
            if p is None:errors.append('Referencia inventada o no aprobada');continue
            start,end=span['start_char'],span['end_char']
            if start>=end or end>len(p['text']) or p['text'][start:end]!=span['quote']:
                errors.append('Cita textual o posición no coincide con el original')
    if not required<=covered:errors.append('Faltan componentes esenciales')
    return {'structurally_valid':not errors,'errors':list(dict.fromkeys(errors)),
            'coverage':len(required & covered)/len(required),'component_coverage_is_semantic_proof':False,
            'generation_allowed':False}


def validate_answer(payload, question, passages, components, *, reviews=None, adjudication=None, claim_reviews=None):
    audit=audit_answer(payload,passages,components)
    if not audit['structurally_valid'] or payload['status']=='abstention':
        return {**audit,'release_allowed':False,'answer':None}
    guard=decide_generation(question,passages,reviews=reviews,adjudication=adjudication)
    errors=list(audit['errors'])
    if not guard['generation_allowed']:errors.append('Consulta o evidencia no aprobada por Generation Guard')
    if not adjudication or adjudication.get('component_plan_sha256')!=component_plan_digest(components):
        errors.append('Plan de componentes sin adjudicación vinculada')
    claim_reviews=claim_reviews or {};by_ref={p['ref']:p for p in passages}
    for claim in payload['claims']:
        # Único atajo automático: fragmento íntegro literal de documento ES.
        # Su suficiencia para la consulta ya debe estar adjudicada en el guard.
        literal=all(by_ref[s['ref']].get('metadata',{}).get('language')=='es' and
                    claim['text_es']==by_ref[s['ref']]['text'] and s['start_char']==0 and
                    s['end_char']==len(by_ref[s['ref']]['text']) for s in claim['evidence'])
        review=claim_reviews.get(claim_fingerprint(claim,passages),{})
        human=bool(review.get('human_verified') is True and review.get('reviewer') and review.get('reviewed_at')
                   and review.get('language')=='es' and review.get('entailment_confirmed') is True
                   and review.get('conditions_preserved') is True and review.get('rationale'))
        if not literal and not human:errors.append('Paráfrasis o traducción sin revisión semántica vinculada')
    allowed=not errors
    answer=None
    if allowed:
        lines=[]
        for claim in payload['claims']:
            refs=list(dict.fromkeys(s['ref'] for s in claim['evidence']))
            citations=' '.join(f'[{ref}, p. {by_ref[ref]["page"]}]' for ref in refs)
            lines.append(claim['text_es']+' '+citations)
        answer='\n\n'.join(lines)
    return {**audit,'errors':list(dict.fromkeys(errors)),'guard':guard,'release_allowed':allowed,
            'answer':answer,'generation_allowed':False,'note':'No equivale a validación clínica general.'}

# El modelo aporta una cita exacta; los offsets Unicode se calculan localmente.
import copy
MODEL_ANSWER_SCHEMA=copy.deepcopy(ANSWER_SCHEMA)
_model_span=MODEL_ANSWER_SCHEMA['properties']['claims']['items']['properties']['evidence']['items']
_model_span['required']=['ref','quote']
_model_span['properties'].pop('start_char');_model_span['properties'].pop('end_char')


def align_model_answer(payload, passages):
    if list(Draft202012Validator(MODEL_ANSWER_SCHEMA).iter_errors(payload)):
        raise ValueError('Salida estructurada del modelo inválida')
    result=copy.deepcopy(payload);by_ref={p['ref']:p for p in passages}
    for claim in result['claims']:
        for span in claim['evidence']:
            if span['ref'] not in by_ref:raise ValueError('Referencia no aprobada')
            text=by_ref[span['ref']]['text'];quote=span['quote'];start=text.find(quote)
            if start<0 or text.find(quote,start+1)>=0:raise ValueError('Cita ausente o ambigua en el original')
            span.update(start_char=start,end_char=start+len(quote))
    return result
