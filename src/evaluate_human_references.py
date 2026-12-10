"""Evalúa localmente referencias humanas por consulta y contexto exactos.

No crea clientes remotos, no amplía fragmentos y no convierte una etiqueta de
suficiencia del contexto en aprobación semántica de la salida del generador.
"""
import argparse
import copy
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from evaluate_challenge import confusion
from grounded_answers import digest, align_model_answer, audit_answer
from semantic_sufficiency import assess_sufficiency
from semantic_sufficiency_experimental import assess_components

ROOT=Path(__file__).resolve().parent
PACKET=ROOT/'data/review_packets/dentist_mvp_13_20261205'
ARCHIVE=ROOT/'data/experimentos/bedrock_priority_20261205'
OUT=ROOT/'data/experimentos/human_reference_20261205'


def input_digest(case):
    return digest({'question':case['question'],'passages':case['passages']})


def consolidate(manifest,answers):
    cases=manifest['cases'];reviews=answers['cases']
    if len({c['id'] for c in cases})!=len(cases) or len({r['id'] for r in reviews})!=len(reviews):
        raise ValueError('IDs de caso/revisión duplicados')
    by_id={r['id']:r for r in reviews}
    if set(by_id)!={c['id'] for c in cases}:raise ValueError('Casos y revisiones no coinciden')
    refs=[]
    for c in cases:
        r=by_id[c['id']];key=input_digest(c)
        if c.get('review_input_sha256')!=key or r.get('review_input_sha256')!=key:
            raise ValueError('La revisión no corresponde al input exacto: '+c['id'])
        status=r.get('status')
        if status not in {'A','P','I','C','F','R',None}:raise ValueError('Etiqueta no admitida')
        pending=bool(r.get('scope_ambiguity_to_resolve_before_binary_scoring') or r.get('adjudication_discrepancy_pending'))
        eligible=status in {'A','I','F'} and not pending
        refs.append({'id':c['id'],'question':c['question'],'passages':copy.deepcopy(c['passages']),
            'review_input_sha256':key,'human_status':status,'binary_eligible':eligible,
            'expected_sufficient':status=='A' if eligible else None,
            'reviewer':r.get('reviewer'),'recorded_at':r.get('recorded_at'),
            'reviewed_at_declared_by_reviewer':r.get('reviewed_at'),
            'human_second_pass_received':r.get('second_pass_received',False),
            'reference_scope':'single_reviewer_first_pass_exact_documentary_question_not_independent_clinical_gold',
            'clinical_release_allowed':False})
    return {'created_utc':datetime.now(timezone.utc).isoformat(),'cases':refs,
        'source_manifest_sha256':digest(manifest),'source_answers_sha256':digest(answers),
        'status_counts':dict(Counter(c['human_status'] for c in refs)),
        'eligible_cases':sum(c['binary_eligible'] for c in refs),'clinical_validation':False,
        'human_second_passes_complete':sum(c['human_second_pass_received'] for c in refs),
        'holdout_used':False,'production_guard_unchanged':True}


def match_exact(reference,cases):
    matches=[c for c in cases if input_digest(c)==reference['review_input_sha256']]
    if len(matches)>1:raise ValueError('Caché ambigua para consulta/contexto')
    return matches[0] if matches else None


def summarize(rows,planned):
    known=[r for r in rows if r['reference_binary_eligible']]
    pairs=[(r['expected_sufficient'],r['prediction']['status']=='sufficient') for r in known]
    metrics=confusion(pairs) if pairs else None
    return {'available_cases':len(rows),'planned_cases':planned,
        'availability_coverage':len(rows)/planned if planned else None,
        'binary_reference_cases':len(known),'positive_reference_cases':sum(r['expected_sufficient'] for r in known),
        'negative_reference_cases':sum(not r['expected_sufficient'] for r in known),
        'decision_coverage':sum(r['prediction']['status']!='unknown' for r in known)/len(known) if known else None,
        'statuses':dict(Counter(r['prediction']['status'] for r in rows)),
        'unknown_as_non_sufficient':metrics,
        'false_sufficient_ids':[r['id'] for r in known if not r['expected_sufficient'] and r['prediction']['status']=='sufficient'],
        'negative_reference_performance_evaluable':any(not r['expected_sufficient'] for r in known)}


def read_archive(folder,phase):
    suite=json.loads((folder/(phase+'_suite.json')).read_text())
    raw=[json.loads(l) for l in (folder/(phase+'_results.jsonl')).read_text().splitlines()]
    rows={r['id']:r for r in raw}
    if len(rows)!=len(raw):raise ValueError('Resultados archivados duplicados')
    journal=[json.loads(l) for l in (folder/'budget.jsonl').read_text().splitlines()]
    completed=[r for r in journal if r['event']=='completed' and r['phase']==phase]
    done={r['case_id']:r for r in completed}
    if len(done)!=len(completed):raise ValueError('Respuestas completadas duplicadas en ledger')
    if not set(rows)<={c['id'] for c in suite['cases']}:raise ValueError('Resultado fuera de suite')
    for id,row in rows.items():
        event=done.get(id)
        if not event or event['suite_sha256']!=digest(suite) or digest(row['prediction'])!=digest(event['payload']):
            raise ValueError('Predicción no vinculada al ledger: '+phase+':'+id)
    return suite['cases'],rows,done


def evaluate_sufficiency(refs,archive):
    methods={'conservative':[],'experimental_components':[],'nova_archived':[]}
    cached,rows,done=read_archive(archive,'P0_sufficiency')
    for c in refs['cases']:
        base={'id':c['id'],'review_input_sha256':c['review_input_sha256'],
            'reference_binary_eligible':c['binary_eligible'],'expected_sufficient':c['expected_sufficient']}
        methods['conservative'].append({**base,'prediction':assess_sufficiency(c['question'],c['passages'])})
        methods['experimental_components'].append({**base,'prediction':assess_components(c['question'],c['passages'])})
        match=match_exact(c,cached)
        if match and match['id'] in rows:
            r=rows[match['id']]
            methods['nova_archived'].append({**base,'prediction':r['prediction'],'archived_case_id':match['id'],
                'request_sha256':done[match['id']]['request_sha256'],'new_remote_calls':0})
    return {'methods':{name:{'summary':summarize(rows,len(refs['cases'])),'cases':rows} for name,rows in methods.items()},
        'new_remote_calls':0,'labels_are_context_sufficiency_not_output_validation':True,
        'limitations':['Referencias de desarrollo de un único revisor, sin validación clínica independiente.',
            'Unknown cuenta como no sufficient solo en matriz global; se informa cobertura de decisión.',
            'No extrapolar resultados de caché al resto de casos ni heredar etiqueta por compartir consulta sin contexto exacto.',
            'Una referencia A no se pasa al guard ni autoriza respuestas automáticamente.']}


def evaluate_generation(refs,archive):
    reports={};review_queue=[]
    for phase in ('P2_generation','P2_generation_neutral'):
        cached,rows,done=read_archive(archive,phase);observed=[]
        for c in refs['cases']:
            match=match_exact(c,cached)
            if not match or match['id'] not in rows:continue
            r=rows[match['id']];payload=align_model_answer(r['prediction'],match['passages'])
            audit=audit_answer(payload,match['passages'],match['components'])
            item={'id':c['id'],'archived_case_id':match['id'],'review_input_sha256':c['review_input_sha256'],
                'expected_status_from_human_context_label':'answer' if c['expected_sufficient'] else 'abstention',
                'payload':payload,'audit':audit,'request_sha256':done[match['id']]['request_sha256'],
                'human_claim_faithfulness':None,'human_completeness':None,'human_translation_fidelity':None,
                'human_answer_semantic_review_received':False,'clinical_release_allowed':False}
            observed.append(item)
            review_queue.append({**item,'phase':phase,'question':c['question'],'passages':c['passages'],
                'reviewer':'','reviewed_at':None,'human_semantic_adjudication':None})
        reports[phase]={'available_cases':len(observed),'planned_references':len(refs['cases']),
            'structurally_valid':sum(r['audit']['structurally_valid'] for r in observed),
            'human_semantic_metrics':None,'human_output_reviews':0,'cases':observed}
    return {'variants':reports,'new_remote_calls':0,'clinical_release_allowed':False,
        'limitation':'La revisión humana del contexto no juzgó estas salidas. Solo se audita mecánicamente contrato/citas, sin fabricar juicios humanos.'},review_queue


def run(packet=PACKET,archive=ARCHIVE,output=OUT):
    packet,archive,output=map(Path,(packet,archive,output));output.mkdir(parents=True,exist_ok=True)
    if (output/'human_reference_manifest.json').exists():raise FileExistsError('Conservar evaluación previa; usar directorio nuevo')
    manifest=json.loads((packet/'manifest.json').read_text());answers=json.loads((packet/'respuestas.json').read_text())
    refs=consolidate(manifest,answers);suff=evaluate_sufficiency(refs,archive);gen,queue=evaluate_generation(refs,archive)
    for name,value in [('human_reference_manifest.json',refs),('sufficiency_evaluation.json',suff),
                       ('generation_structure_evaluation.json',gen),('generated_outputs_for_human_review.json',queue)]:
        with (output/name).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2)
    return {'human_status_counts':refs['status_counts'],'eligible':refs['eligible_cases'],
        'methods':{name:value['summary'] for name,value in suff['methods'].items()},
        'generation':{name:{k:v for k,v in value.items() if k!='cases'} for name,value in gen['variants'].items()},
        'new_remote_calls':0,'clinical_release_allowed':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT)
    args=parser.parse_args();print(json.dumps(run(output=args.output_dir),ensure_ascii=False,indent=2))
