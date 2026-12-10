"""Exportación de salidas exactas para juicio humano; nunca concede aprobaciones."""
import copy
import hashlib
import json
from pathlib import Path
from datetime import datetime
EXPECTED_MANIFEST_SHA256=None
SCORES=['faithfulness','completeness','relevance','negation_preservation',
        'condition_exception_preservation','source_attribution','translation_fidelity','citation_support']


def canonical(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def sha(v):return hashlib.sha256(v).hexdigest()


def export(folder,target):
    folder,target=Path(folder),Path(target);target.mkdir()
    manifest=json.loads((folder/'manifest.json').read_text());jobs={j['job_id']:j for j in manifest['jobs']+manifest['conditional_arm_jobs']}
    entries=[]
    for path in sorted((folder/'results').glob('*.json')):
        row=json.loads(path.read_text());job=jobs[row['job']['job_id']];case=job['case'];raw=row['record']['raw_text']
        try:claims=json.loads(raw).get('claims',[])
        except (ValueError,AttributeError):claims=[]
        judgments=[]
        for i,c in enumerate(claims if isinstance(claims,list) else []):
            if not isinstance(c,dict):continue
            judgments.append({'claim_index':i,'claim_sha256':sha(canonical(c).encode()),
                'support_relation':None,'relevance':None,'negation_preservation':None,
                'condition_exception_preservation':None,'translation_fidelity':None,'notes':None,
                'citation_judgments':[{'citation_index':j,'citation_sha256':sha(canonical(s).encode()),'support':None} for j,s in enumerate(c.get('evidence',[]) if isinstance(c.get('evidence',[]),list) else [])]})
        entries.append({'entry_id':job['job_id'],'raw_output':raw,'output_bytes_sha256':sha(raw.encode()),
            'question':case['question'],'context':case['passages'],'question_sha256':sha(case['question'].strip().encode()),
            'context_sha256':sha(canonical(case['passages']).encode()),'request_sha256':row['record']['request_sha256'],
            'reviewer':None,'reviewer_role':'odontólogo (autodeclarado)','recorded_at':None,
            'human_judgments':{**{k:None for k in SCORES},'notes':None,'rationale':None},'claim_judgments':judgments})
    form={'schema_version':1,'purpose':'human_review_only_no_guard_integration','entries':entries}
    bindings={'form_template':copy.deepcopy(form),'benchmark_manifest_sha256':sha((folder/'manifest.json').read_bytes())}
    def write(path,value):
        with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2)
    write(target/'review_template.json',form);write(target/'bindings_manifest.json',bindings)
    source=Path(__file__).read_text().replace('EXPECTED_MANIFEST_SHA256=None',"EXPECTED_MANIFEST_SHA256="+repr(sha((target/'bindings_manifest.json').read_bytes())))
    with (target/'validate_reviews.py').open('x') as f:f.write(source)
    return {'entries':len(entries),'prefilled_judgments':0}


def validate(reviews,bindings,expected_hash):
    if sha(Path(bindings).read_bytes())!=expected_hash:raise ValueError('Manifiesto alterado')
    template=json.loads(Path(bindings).read_text())['form_template'];form=json.loads(Path(reviews).read_text())
    if set(form)!=set(template) or form['schema_version']!=1 or form['purpose']!=template['purpose'] or len(form['entries'])!=len(template['entries']):raise ValueError('Formulario alterado')
    def score(v):
        if v is None or type(v) is int and v in (0,1,2) or type(v) is str and v in ('NA','ND'):return
        raise ValueError('Puntuación fuera de escala')
    def text(v):
        if v is not None and type(v) is not str:raise ValueError('Texto o null requerido')
    for entry,original in zip(form['entries'],template['entries']):
        current=copy.deepcopy(entry)
        if set(entry)!=set(original):raise ValueError('Campos alterados')
        for key in ('reviewer','recorded_at'):text(entry[key]);current[key]=None
        if entry['recorded_at'] is not None and datetime.fromisoformat(entry['recorded_at'].replace('Z','+00:00')).tzinfo is None:raise ValueError('Fecha requiere zona horaria')
        if set(entry['human_judgments'])!=set(original['human_judgments']):raise ValueError('Criterios alterados')
        for key,value in entry['human_judgments'].items():
            if key in SCORES:score(value)
            else:text(value)
        current['human_judgments']=original['human_judgments']
        if len(current['claim_judgments'])!=len(original['claim_judgments']):raise ValueError('Afirmaciones alteradas')
        for c,o in zip(current['claim_judgments'],original['claim_judgments']):
            if set(c)!=set(o) or c['support_relation'] not in (None,'supported','unsupported','contradicted','insufficient_evidence','not_assessable'):raise ValueError('Relación/campos fuera de escala')
            for key in ('relevance','negation_preservation','condition_exception_preservation','translation_fidelity'):score(c[key]);c[key]=None
            text(c['notes']);c['notes']=None;c['support_relation']=None
            for s in c['citation_judgments']:score(s['support']);s['support']=None
        if canonical(current)!=canonical(original):raise ValueError('Salida/hash/identidad/contexto alterado')
    return {'integrity_and_scales_valid':True,'entries':len(form['entries']),'scope':'Integrity and scales only; no guard approvals'}


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--reviews',type=Path)
    args=parser.parse_args();here=Path(__file__).resolve().parent
    print(json.dumps(validate(args.reviews or here/'review_template.json',here/'bindings_manifest.json',EXPECTED_MANIFEST_SHA256)))
