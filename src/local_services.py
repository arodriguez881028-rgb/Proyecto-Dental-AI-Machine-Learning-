"""Local Ollama startup/readiness checks; no downloads and no cloud clients."""
from pathlib import Path
import json,os,shutil,socket,subprocess,time
from urllib.request import build_opener,ProxyHandler,HTTPRedirectHandler
ROOT=Path(__file__).resolve().parent
BASE='http://127.0.0.1:11434'
EMBEDDING_MODEL='qwen3-embedding:0.6b'
DRAFT_MODEL='qwen3:1.7b'
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None

def ollama_status(timeout=2):
    try:
        opener=build_opener(ProxyHandler({}),NoRedirect())
        with opener.open(BASE+'/api/tags',timeout=timeout) as response:data=json.load(response)
        models={row['name'] for row in data['models']}
        return {'available':True,'models':sorted(models),'embedding_installed':EMBEDDING_MODEL in models,'draft_installed':DRAFT_MODEL in models}
    except (OSError,ValueError,TypeError,KeyError):
        return {'available':False,'models':[],'embedding_installed':False,'draft_installed':False}

def find_ollama():
    return shutil.which('ollama') or next((str(p) for p in (Path('/opt/homebrew/bin/ollama'),Path('/usr/local/bin/ollama')) if p.is_file()),None)

def ensure_ollama(wait_seconds=15):
    state=ollama_status()
    if state['available']:return {**state,'started':False}
    # Do not start a duplicate server when the local port is already occupied.
    try:
        with socket.create_connection(('127.0.0.1',11434),timeout=.5):
            return {**state,'started':False,'error':'El puerto local11434 está ocupado, pero su API no responde correctamente.'}
    except OSError:pass
    executable=find_ollama()
    if not executable:return {**state,'started':False,'error':'No se encuentra el ejecutable de Ollama instalado.'}
    logs=ROOT/'.runtime/services';logs.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env.update(OLLAMA_HOST='127.0.0.1:11434',OLLAMA_DEBUG='false')
    with (logs/'ollama.log').open('ab') as log:
        process=subprocess.Popen([executable,'serve'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    deadline=time.monotonic()+wait_seconds
    while time.monotonic()<deadline:
        state=ollama_status(timeout=.5)
        if state['available']:
            (logs/'ollama.pid').write_text(str(process.pid)+'\n')
            return {**state,'started':True,'pid':process.pid}
        if process.poll() is not None:break
        time.sleep(.25)
    return {**state,'started':True,'pid':process.pid,'error':'Ollama no quedó listo a tiempo. Consulta .runtime/services/ollama.log.'}

if __name__=='__main__':
    try:state=ensure_ollama()
    except OSError:state={'available':False,'error':'No se pudo iniciar el servicio local de Ollama.'}
    if state['available']:
        print('Ollama local disponible en 127.0.0.1:11434.')
        if not state['embedding_installed']:print('Falta el modelo de búsqueda. Instálalo manualmente con: ollama pull '+EMBEDDING_MODEL)
    else:print('Aviso: '+state.get('error','Ollama no disponible')+' Vision puede seguir funcionando.')
