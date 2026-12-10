"""User-controlled local drafts. Does not authorize clinical release or import cloud SDKs."""
from pathlib import Path
import json,re,subprocess,sys,time,hashlib
ROOT=Path(__file__).resolve().parent
MODEL='qwen3:1.7b'
class LocalDraftError(RuntimeError):pass

def prepare_request(question,passages):
    from generation_guard import query_gate
    from evidence_utils_v3 import ORGANIZATIONS
    from query_utils import normalize_text
    _,reason=query_gate(question)
    if reason:raise LocalDraftError('La consulta necesita aclaración o no está cubierta: '+reason)
    text=normalize_text(question);orgs=[o for o,pattern in ORGANIZATIONS.items() if re.search(r'\b(?:'+pattern+r')\b',text)]
    if len(orgs)>1:raise LocalDraftError('La comparación de organizaciones requiere revisión de las fuentes.')
    selected=[];chars=0;seen=set()
    for p in passages:
        if p.get('evidence_validation',{}).get('status')=='excluded':continue
        if orgs and p.get('metadata',{}).get('organization')!=orgs[0]:continue
        ref=p.get('ref');body=p.get('text','');source=p.get('source');page=p.get('page')
        if not (isinstance(ref,str) and re.fullmatch(r'F\d+',ref) and body.strip() and isinstance(source,str) and type(page) is int and page>0):continue
        if ref in seen:raise LocalDraftError('Referencias duplicadas; no se puede atribuir el borrador con seguridad.')
        if chars+len(body)>8500:continue  # Skip whole fragments; do not silently truncate conditions.
        seen.add(ref)
        selected.append({'ref':ref,'text':body,'source':source,'page':page});chars+=len(body)
        if len(selected)==5:break
    if not selected:raise LocalDraftError('No hay fragmentos compatibles para preparar un borrador local.')
    refs=[p['ref'] for p in selected]
    schema={'type':'object','additionalProperties':False,'required':['paragraphs','limitation'],
      'properties':{'paragraphs':{'type':'array','maxItems':3,'items':{'type':'object','additionalProperties':False,'required':['text','refs'],'properties':{'text':{'type':'string','minLength':1,'maxLength':700},'refs':{'type':'array','minItems':1,'maxItems':3,'uniqueItems':True,'items':{'type':'string','enum':refs}}}}},
       'limitation':{'type':'string','maxLength':600}}}
    return {'question':question,'passages':selected,'model':MODEL,'schema':schema,'request_sha256':hashlib.sha256(json.dumps({'q':question,'p':selected},sort_keys=True,ensure_ascii=False).encode()).hexdigest()}

def validate_draft(payload,request):
    import jsonschema
    try:jsonschema.validate(payload,request['schema'])
    except (jsonschema.ValidationError,jsonschema.SchemaError) as e:raise LocalDraftError('El modelo no devolvió un borrador con referencias válidas.') from e
    allowed={p['ref']:p for p in request['passages']}
    for paragraph in payload['paragraphs']:
        if re.search(r'\bF\d+\b',paragraph['text']):raise LocalDraftError('El modelo insertó referencias fuera de los campos controlados.')
        if any(ref not in allowed for ref in paragraph['refs']):raise LocalDraftError('Referencia desconocida.')
    return {**payload,'status':'draft' if payload['paragraphs'] else 'insufficient','model':MODEL,'experimental':True,'clinical_release_allowed':False,'citation_ids_resolved':True,'semantic_support_verified':False,'request_sha256':request['request_sha256']}

class LocalDraftJob:
    def __init__(self,request):
        self.request=request;self.started=time.monotonic();self.cancelled=False;self.finished=False;self.result=None;self.error=None
        self.process=subprocess.Popen([sys.executable,str(ROOT/'local_documentary_draft_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        self.process.stdin.write(json.dumps(request,ensure_ascii=False));self.process.stdin.close()
    def cancel(self):
        self.cancelled=True
        if self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=1)
        self.close();self.finished=True;self.result=None
    def close(self):
        for stream in (self.process.stdout,self.process.stderr):
            if stream and not stream.closed:stream.close()
    def poll(self):
        if self.cancelled or self.finished:return True
        if time.monotonic()-self.started>180:
            self.cancel();self.error='El borrador superó el tiempo máximo y se detuvo.';return True
        if self.process.poll() is None:return False
        self.finished=True
        try:
            raw=json.loads(self.process.stdout.read(30000))
            if self.process.returncode or raw.get('status')=='error':raise LocalDraftError(raw.get('message','Error del generador local.'))
            self.result=validate_draft(raw['draft'],self.request)
        except (ValueError,TypeError,LocalDraftError) as e:self.error=str(e)
        finally:self.close()
        return True
