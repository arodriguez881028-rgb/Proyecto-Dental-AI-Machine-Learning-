"""Parser exploratorio: objeto estricto o UN envoltorio JSON Markdown completo.

No modifica campos ni bytes de origen. Nunca se importa en la ruta operativa.
La extracción autorizada se registra aparte de las métricas históricas estrictas.
"""
import hashlib
import json
import math
import re
from jsonschema import Draft202012Validator


def object_json(text):
    def pairs(xs):
        result={}
        for key,value in xs:
            if key in result:raise ValueError('duplicate_key:'+key)
            result[key]=value
        return result
    def constant(value):raise ValueError('nonstandard_constant:'+value)
    value=json.loads(text,object_pairs_hook=pairs,parse_constant=constant)
    if not isinstance(value,dict):raise ValueError('object_required')
    def check(v):
        if isinstance(v,float) and not math.isfinite(v):raise ValueError('nonfinite_number')
        if isinstance(v,str):v.encode('utf-8',errors='strict')
        if isinstance(v,dict):
            for k,x in v.items():check(k);check(x)
        if isinstance(v,list):
            for x in v:check(x)
    check(value);return value


def parse_response(raw,*,schema=None):
    """accepted valida objeto y, si se aporta, esquema; contrato/semántica aparte."""
    if not isinstance(raw,str):raise TypeError('raw debe ser texto')
    result={'raw_utf8_sha256':hashlib.sha256(raw.encode()).hexdigest(),
        'strict_original_object_valid':False,'extraction_used':False,
        'inner_object_valid':False,'schema_valid':None,'accepted':False,
        'object_text':None,'object':None,'error':None,
        'fence_markers':[],'markdown_block_count':0,'content_outside_block':None,'semantic_validity':None,
        'historical_metrics_modified':False,'release_allowed':False}
    # Posiciones informativas del envoltorio, no búsqueda permisiva de objetos.
    markers=list(re.finditer(r'(?m)^[ \t]*```[^\r\n]*',raw))
    result['fence_markers']=[{'start_char':m.start(),'end_char':m.end(),
        'start_byte':len(raw[:m.start()].encode()),'end_byte':len(raw[:m.end()].encode()),'marker':m.group()} for m in markers]
    result['markdown_block_count']=len(markers)//2 if len(markers)%2==0 else None
    try:
        value=object_json(raw);start=0;end=len(raw)
        result['strict_original_object_valid']=True
    except ValueError as original_error:
        full=re.fullmatch(r'\s*```[ \t]*json[ \t]*\r?\n(?P<body>[\s\S]*?)\r?\n```[ \t]*\s*',raw,re.I)
        if not full or len(markers)!=2 or not re.fullmatch(r'```[ \t]*json',markers[0].group().strip(),re.I) or markers[1].group().strip()!='```':
            result['content_outside_block']=bool(markers and (raw[:markers[0].start()].strip() or raw[markers[-1].end():].strip()))
            result['error']='not_strict_object_or_single_complete_json_fence';return result
        start,end=full.span('body');result['extraction_used']=True
        result['content_outside_block']=False
        try:value=object_json(raw[start:end])
        except ValueError as exc:result['error']=str(exc);return result
    result.update(inner_object_valid=True,object_text=raw[start:end],object=value,
        object_start_char=start,object_end_char=end,
        object_start_byte=len(raw[:start].encode()),object_end_byte=len(raw[:end].encode()))
    if schema is not None:
        errors=list(Draft202012Validator(schema).iter_errors(value))
        result['schema_valid']=not errors
        result['schema_errors']=[{'path':list(e.absolute_path),'validator':e.validator,'message':e.message} for e in errors]
        if errors:result['error']='schema_violation';return result
    result['accepted']=True;return result
