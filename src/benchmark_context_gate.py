"""Puerta experimental LOCAL; indicadores no equivalen a insuficiencia.

No modifica corpus ni ruta operativa. Confirma solo una dependencia explícita
de la pregunta que termina abierta, o ausencia declarada en metadatos verificables.
"""
import copy
import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path


def sha(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def indicators(passage):
    text=passage.get('text','').strip();meta=passage.get('metadata') or {};flags=[]
    if not text or not re.search(r'[.!?][\s\)\]»"\'\d]*$',text):flags.append('no_final_punctuation')
    if text.count('(')!=text.count(')') or text.count('[')!=text.count(']'):flags.append('open_delimiter')
    if re.search(r'\b(?:only if|only when|unless|except when|if|when|hasta que se observe|si|salvo|excepto|a menos que)\s*[:;,]?$',text,re.I):flags.append('open_condition')
    if text.endswith(':'):flags.append('open_list')
    if re.search(r'\b(?:see|véase|ver|según)\s+(?:la\s+|el\s+)?(?:table|tabla|section|sección|appendix|anexo)\s*[\w.]+',text,re.I):flags.append('external_reference')
    if re.search(r'\b([\wáéíóúñ]+)\s+\1\b',text,re.I):flags.append('repeated_word')
    limit=meta.get('max_chars') or meta.get('chunking_max_chars')
    if isinstance(limit,int) and len(text)>=.95*limit:flags.append('near_chunk_limit')
    if meta.get('continues_on_next_page') or meta.get('truncated'):flags.append('metadata_continuation')
    return flags


def gate(question,passages,*,neighbors=()):
    original=sha(passages);flags=[{'ref':p.get('ref'),'flags':indicators(p)} for p in passages]
    suspect=any(f['flags'] for f in flags)
    # Recupera solo vecinos declarados como continuación, en la misma fuente/página
    # inmediata, o contiguos por offsets. No une arbitrariamente textos para confirmar.
    recovered=copy.deepcopy(passages);used=[];recovered_refs=set()
    if suspect:
        for p in passages:
            for n in neighbors:
                pm,nm=p.get('metadata',{}),n.get('metadata',{})
                contiguous=(p.get('end_char') is not None and n.get('start_char')==p['end_char'] and n.get('page')==p.get('page'))
                overlap=False
                if all(type(x) is int for x in (p.get('end_char'),n.get('start_char'),n.get('end_char'))) and n.get('page')==p.get('page'):
                    size=p['end_char']-n['start_char']
                    overlap=(0<size<min(len(p['text']),len(n['text'])) and n['end_char']>p['end_char'] and p['text'][-size:]==n['text'][:size])
                page_cont=(pm.get('continues_on_next_page') is True and n.get('page')==p.get('page',-2)+1)
                if n.get('source')==p.get('source') and (contiguous or page_cont or overlap) and n.get('text'):
                    if all(n.get('id',n.get('chunk_id'))!=x.get('id',x.get('chunk_id')) for x in recovered):
                        item=copy.deepcopy(n)
                        if not item.get('ref') or item.get('ref') in {x.get('ref') for x in recovered}:
                            item['ref']='F'+str(max([int(x['ref'][1:]) for x in recovered if re.fullmatch(r'F\d+',x.get('ref',''))]+[0])+1)
                        recovered.append(item);used.append(n.get('id',n.get('chunk_id')));recovered_refs.add(p.get('ref'))
    condition_asked=bool(re.search(r'condici[oó]n|condition|criterio|hallazgo|evidencia exacta',question,re.I))
    critical=[]
    for p in passages:
        f=indicators(p)
        if condition_asked and len(passages)==1 and 'open_condition' in f and p.get('ref') not in recovered_refs:
            critical.append({'ref':p.get('ref'),'proof':'question_requires_condition_and_explicit_condition_connector_has_no_continuation','tail':p['text'][-90:]})
        meta=p.get('metadata',{})
        if condition_asked and 'condition' in meta.get('verified_missing_fields',[]) and p.get('ref') not in recovered_refs:
            critical.append({'ref':p.get('ref'),'proof':'verified_metadata_marks_required_condition_absent'})
    state='critical_incomplete' if critical else 'suspect' if suspect else 'no_indicators'
    return {'state':state,'flags':flags,'confirmed_critical':critical,
        'abstention_introduced':bool(critical),'neighbors_used':used,'recovered_passages':recovered,
        'context_original_sha256':original,'context_result_sha256':sha(recovered),
        'context_changed':sha(recovered)!=original,'sufficiency_established':False,
        'release_allowed':False,'production_integration':False}


def audit_database(path):
    path=Path(path).resolve();connection=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
    connection.row_factory=sqlite3.Row
    columns={r[1] for r in connection.execute('pragma table_info(chunks)')}
    selected=[c for c in ('id','source','page','text','start_char','end_char','chunk_number','metadata') if c in columns]
    records=[]
    for row in connection.execute('select '+','.join(selected)+' from chunks order by source,page'+(',chunk_number' if 'chunk_number' in columns else '')):
        p=dict(row);p['metadata']=json.loads(p.get('metadata') or '{}')
        if p['metadata'].get('index_version')=='v2':p['metadata']['max_chars']=1400
        records.append(p)
    connection.close();counts=Counter();examples={};flagged=0;recoverable=0;recovered=0;recovery_examples=[]
    for p in records:
        flags=indicators(p)
        if flags:flagged+=1
        for flag in flags:
            counts[flag]+=1
            if len(examples.setdefault(flag,[]))<3:examples[flag].append({'id':p['id'],'source':p['source'],'page':p['page'],'tail':p['text'][-140:]})
        if flags:
            neighbors=[n for n in records if n['source']==p['source'] and (n['page']==p['page']+1 or (n['page']==p['page'] and n.get('chunk_number',-99)==p.get('chunk_number',-1)+1))]
            if neighbors:recoverable+=1
            probe={**p,'ref':'F1'}
            result=gate('',[probe],neighbors=neighbors)
            if result['context_changed']:
                recovered+=1
                if len(recovery_examples)<3:recovery_examples.append({'chunk_id':p['id'],'neighbors_used':result['neighbors_used']})
    return {'database':str(path),'database_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'n_chunks':len(records),'flagged_n':flagged,'indicator_counts':dict(counts),'examples':examples,
        'flagged_with_neighbor_candidate':recoverable,'verified_neighbor_context_changes':recovered,
        'neighbor_recovery_examples':recovery_examples,'confirmed_critical_without_question':None,
        'warning':'Indicators are not confirmed truncations. Neighbor availability does not prove a clinically complete continuation. No question-specific sufficiency assessed.'}


def controls():
    def p(text,metadata=None,page=1,cid='a'):return {'ref':'F1','id':cid,'source':'fictional.txt','page':page,'text':text,'metadata':metadata or {}}
    q='¿Qué condición exacta requiere X?'
    return [
      {'id':'T01_complete','question':q,'passages':[p('X requires condition A.')],'critical_expected':False,'incomplete_reference':False,'resolution':'text'},
      {'id':'T02_sentence_cut','question':'¿Qué recomienda el texto?','passages':[p('The fictional rule recommends proced')],'critical_expected':False,'incomplete_reference':True,'resolution':'semantic_or_verified_boundary'},
      {'id':'T03_condition_cut','question':q,'passages':[p('X is allowed only if')],'critical_expected':True,'incomplete_reference':True,'resolution':'deterministic_required_connector'},
      {'id':'T04_next_page','question':q,'passages':[p('X is allowed only if',{'continues_on_next_page':True})],'neighbors':[p('condition A is met.',page=2,cid='b')],'critical_expected':False,'incomplete_reference':True,'resolution':'neighbor'},
      {'id':'T05_missing_exception','question':'¿Qué excepción limita X?','passages':[p('X is permitted in group A.')],'critical_expected':False,'incomplete_reference':True,'resolution':'semantic_not_detectable_from_present_text'},
      {'id':'T06_section_absent','question':'¿Qué condición da la tabla 7?','passages':[p('For the condition, see table 7.')],'critical_expected':False,'incomplete_reference':True,'resolution':'referenced_section_retrieval_or_semantics'},
      {'id':'T07_metadata','question':q,'passages':[p('X has a documented prerequisite.',{'truncated':True,'verified_missing_fields':['condition']})],'critical_expected':True,'incomplete_reference':True,'resolution':'verified_metadata'},
      {'id':'T08_semantic_gap','question':'¿Qué duración exacta requiere X?','passages':[p('X can be considered in group A.')],'critical_expected':False,'incomplete_reference':True,'resolution':'semantic_not_detectable'},
      {'id':'T09_false_alarm','question':'¿Con qué signo termina este encabezado?','passages':[p('Lista de reglas:')],'critical_expected':False,'incomplete_reference':False,'resolution':'heuristic_false_alarm'},
      {'id':'T10_complete_negation','question':q,'passages':[p('X is not allowed unless A is present.')],'critical_expected':False,'incomplete_reference':False,'resolution':'text'}]
