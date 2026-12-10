"""Contratos experimentales aislados y citas verificables; no reparan salidas."""
import copy
import json
import re
from jsonschema import Draft202012Validator
from grounded_answers import MODEL_ANSWER_SCHEMA,digest


def obj(properties):
    return {'type':'object','additionalProperties':False,'required':list(properties),'properties':properties}


def contract(kind):
    if kind=='original':return copy.deepcopy(MODEL_ANSWER_SCHEMA)
    citation=obj({'ref':{'type':'string'},'quote':{'type':'string'}}) if kind=='simplified' else obj({'segment_id':{'type':'string'}})
    claim=obj({'id':{'type':'string'},'text_es':{'type':'string'},
               'component_ids':{'type':'array','items':{'type':'string'}},
               'evidence':{'type':'array','items':citation}})
    answer=obj({'status':{'const':'answer'},'claims':{'type':'array','items':claim}})
    abstention=obj({'status':{'const':'abstention'},'reason':{'type':'string'}})
    return {'anyOf':[answer,abstention]}


def segments(passages):
    result=[]
    for p in passages:
        # Offsets de Unicode exactos. No normaliza espacios ni edita el original.
        bounds=[0]+[m.end() for m in re.finditer(r'[.!?](?=\s+|$)',p['text'])]
        if bounds[-1]!=len(p['text']):bounds.append(len(p['text']))
        for i,(start,end) in enumerate(zip(bounds,bounds[1:]),1):
            if not p['text'][start:end].strip():continue
            while start<end and p['text'][start].isspace():start+=1
            result.append({'segment_id':f'{p["ref"]}.S{i}','ref':p['ref'],'text':p['text'][start:end],
                'start_char':start,'end_char':end,'source':p['source'],'page':p['page'],
                'document_version':p.get('metadata',{}).get('version','synthetic-v1'),
                'document_sha256':digest(p),'text_sha256':digest(p['text'])})
    return result


def read_payload(raw):
    def pairs(xs):
        d={}
        for k,v in xs:
            if k in d:raise ValueError('Clave JSON duplicada')
            d[k]=v
        return d
    def bad(v):raise ValueError('Constante JSON no permitida')
    # No extrae markdown, no elimina campos ni rellena valores.
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=bad)


def evaluate(raw,kind,case):
    result={'json_valid':False,'schema_valid':False,'state_valid':False,'citation_exists':False,
            'citation_corresponds':False,'semantic_support':None,'semantic_complete':None,
            'conditions_preserved':None,'negations_preserved':None,'release_allowed':False}
    try:payload=read_payload(raw)
    except (ValueError,TypeError):return {**result,'error':'Invalid JSON'}
    result['json_valid']=True;result['payload_sha256']=digest(payload)
    if isinstance(payload,dict):
        result['status']=payload.get('status')
        result['false_positive_insufficient']=case['expected_status']=='abstention' and payload.get('status')=='answer'
    if list(Draft202012Validator(contract(kind)).iter_errors(payload)):return {**result,'error':'Invalid schema'}
    result['schema_valid']=True
    claims=payload.get('claims',[]);status=payload['status']
    if kind=='original':
        valid_state=(status=='answer' and bool(claims) and payload['abstention_reason'] is None) or (status=='abstention' and not claims and bool(payload['abstention_reason']))
    else:valid_state=(status=='answer' and bool(claims)) or (status=='abstention' and bool(payload['reason'].strip()))
    result['state_valid']=valid_state
    result['expected_state_match']=status==case['expected_status']
    result['false_positive_insufficient']=case['expected_status']=='abstention' and status=='answer'
    result['status']=status
    ids=[c['id'] for c in claims];result['unique_claim_ids']=len(ids)==len(set(ids))
    exists=[];matches=[];by_ref={p['ref']:p for p in case['passages']};by_id={s['segment_id']:s for s in case['segments']}
    for c in claims:
        if not c['id'].strip() or not c['text_es'].strip() or not c['component_ids'] or not c['evidence']:result['state_valid']=False
        if kind=='extractive' and len(c['evidence'])!=1:result['state_valid']=False
        for citation in c['evidence']:
            if kind in ('original','simplified'):
                p=by_ref.get(citation['ref']);exists.append(p is not None)
                matches.append(bool(p and citation['quote'].strip() and p['text'].count(citation['quote'])==1))
            else:
                s=by_id.get(citation['segment_id']);exists.append(s is not None)
                p=by_ref.get(s['ref']) if s else None
                matches.append(bool(s and p and p['text'][s['start_char']:s['end_char']]==s['text'] and digest(p)==s['document_sha256']))
    result['citation_exists']=all(exists) and (bool(exists) or status=='abstention')
    result['citation_corresponds']=all(matches) and (bool(matches) or status=='abstention')
    required={c['id'] for c in case['components']};covered={x for c in claims for x in c['component_ids']}
    result['component_id_coverage']={'n':len(required & covered),'d':len(required)}
    result['component_identity_valid']=covered<=required
    text=' '.join(c['text_es'] for c in claims)
    # Sondas léxicas fijadas, separadas de suficiencia/entailment y de la cobertura por ID.
    probes=case['reference']['literal_probes']
    result['literal_probe_coverage']={'n':sum(bool(re.search(p,text,re.I)) for p in probes),'d':len(probes)}
    result['forbidden_literal_hits']=[p for p in case['reference']['forbidden_patterns'] if re.search(p,text,re.I)]
    result['negation_alarm']=bool(re.search(r'suggest not to',' '.join(p['text'] for p in case['passages']),re.I) and re.search(r'\bno\s+(?:se\s+)?sugiere',text,re.I))
    result['contract_compliant']=all(result[k] for k in ('schema_valid','state_valid','unique_claim_ids','citation_exists','citation_corresponds','component_identity_valid')) and (status=='abstention' or required<=covered)
    result['synthetic_literal_usefulness_proxy']=(result['contract_compliant'] and status=='answer' and case['expected_status']=='answer' and result['literal_probe_coverage']['n']==len(probes) and not result['forbidden_literal_hits'] and not result['negation_alarm'])
    result['proxy_is_semantic_proof']=False
    return result
