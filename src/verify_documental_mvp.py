"""Verificación local de cierre, sin servicios AWS ni modificación de históricos."""
import compileall
import hashlib
import json
import os
import platform
import socket
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from urllib.request import urlopen
from bedrock_adapter import BedrockConfig
from documental_pilot import execute

ROOT=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    folder=ROOT/'data/documental_evaluation_v1'
    baseline=json.loads((ROOT/'backups/documental_evaluation_20261205T140533Z/manifest.json').read_text())
    unchanged=[];changed=[]
    for name,value in baseline.items():
        # La interfaz es la única modificación intencional de código preexistente.
        if name=='app.py':continue
        if not (ROOT/name).is_file() or sha(ROOT/name)!=value:changed.append(name)
        else:unchanged.append(name)
    dbs={}
    for name in ('indice.sqlite3','indice_v2.sqlite3'):
        p=ROOT/'data'/name
        if not p.exists():continue
        with closing(sqlite3.connect(p.as_uri()+'?mode=ro',uri=True)) as db:
            dbs[name]={'quick_check':db.execute('pragma quick_check').fetchone()[0],
                       'chunks':db.execute('select count(*) from chunks').fetchone()[0]}
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('create virtual table fts_probe using fts5(text)');fts=True
    with urlopen('http://localhost:11434/api/tags',timeout=5) as response:
        models=[m['name'] for m in json.load(response).get('models',[])]
    deps=subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True)
    compiled=all(compileall.compile_file(str(p),quiet=2) for p in ROOT.glob('*.py'))
    env_keys=[];secret_present=False
    if (ROOT/'.env').exists():
        for line in (ROOT/'.env').read_text().splitlines():
            if line.strip() and not line.lstrip().startswith('#') and '=' in line:
                key,value=line.split('=',1);env_keys.append(key.strip())
                if any(k in key.upper() for k in ('SECRET','ACCESS_KEY','SESSION_TOKEN','PASSWORD')) and value.strip():secret_present=True
    # Servidor real en loopback y puerto efímero; siempre cerrarlo al terminar.
    with closing(socket.socket()) as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    log_path=ROOT/'.runtime/final_streamlit.txt';healthy=False
    with log_path.open('w') as log:
        proc=subprocess.Popen([sys.executable,'-m','streamlit','run',str(ROOT/'app.py'),
            '--server.address=127.0.0.1',f'--server.port={port}','--server.headless=true',
            '--browser.gatherUsageStats=false'],cwd='/tmp',stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(40):
                try:
                    with urlopen(f'http://127.0.0.1:{port}/_stcore/health',timeout=.5) as response:
                        healthy=response.status==200
                    if healthy:break
                except OSError:time.sleep(.2)
        finally:
            proc.terminate();proc.wait(timeout=10)
    smoke=subprocess.run([sys.executable,'-c',
        'import sys,json;from pathlib import Path;sys.path.insert(0,sys.argv[1]);from rag_app import run_query;'
        'r=run_query("Tratamiento de caries profundas en adultos",Path(sys.argv[1])/"data/indice_v2.sqlite3");'
        'print(json.dumps({"status":r["status"],"passages":len(r["passages"]),"generation_allowed":r["generation_allowed"]}))',str(ROOT)],
        cwd='/tmp',capture_output=True,text=True,timeout=60)
    from pilot_replay import load_replay
    replay=load_replay()
    return {'python':sys.version,'platform':platform.platform(),'environment':sys.prefix,
        'historical_hashes_checked':len(unchanged)+len(changed),'historical_unchanged':len(unchanged),
        'historical_changed_unexpected':changed,'intentional_preexisting_code_changes':['app.py: replay histórico opcional'],
        'sqlite':dbs,'fts5':fts,'ollama_models':models,'embedding_ready':'qwen3-embedding:0.6b' in models,
        'pip_check_exit':deps.returncode,'pip_check':deps.stdout.strip(),'compile_success':compiled,
        'env_keys_only':env_keys,'env_secret_value_detected':secret_present,
        'default_bedrock_enabled':BedrockConfig().enabled,'streamlit_http_healthy':healthy,
        'query_from_tmp':json.loads(smoke.stdout) if smoke.returncode==0 else {'error':smoke.returncode},
        'replay_cases':len(replay['cases']),'new_pilot_preflight':execute(),
        'new_documentary_ledger_exists':(folder/'attempts.jsonl').exists(),
        'remote_calls_for_original_24_case_proposal':0,'human_clinical_approvals':0,
        'separate_authorized_research_budget':__import__('bedrock_research').budget_summary(),
        'note':'Los tests se registran aparte en final_tests.txt; esta verificación no llama a AWS. La investigación autorizada posterior se informa en su ledger separado.'}


if __name__=='__main__':
    report=verify()
    output=ROOT/'data/documental_evaluation_v1/final_verification.json'
    with output.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2))
