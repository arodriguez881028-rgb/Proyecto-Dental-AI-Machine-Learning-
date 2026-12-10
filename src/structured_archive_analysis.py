"""Diagnóstico RETROSPECTIVO exploratorio, separado del benchmark oficial."""
import argparse
import hashlib
import json
from pathlib import Path
from structured_output_parser import parse_response
from benchmark_contracts import contract,evaluate


def analyze_archive(archive):
    archive=Path(archive)
    manifest=json.loads((archive/'manifest.json').read_text());jobs={j['job_id']:j for j in manifest['jobs']}
    paths=sorted((archive/'results').glob('*.json'))
    if len(paths)!=17:raise ValueError('Este diagnóstico autorizado corresponde exactamente a17salidas archivadas')
    rows=[]
    for path in paths:
        original=path.read_bytes();row=json.loads(original);job=jobs[row['job']['job_id']]
        parsed=parse_response(row['record']['raw_text'],schema=contract(job['contract']))
        assessment=evaluate(parsed['object_text'],job['contract'],job['case']) if parsed['inner_object_valid'] else None
        rows.append({'source_file':str(path.resolve()),'source_file_sha256':hashlib.sha256(original).hexdigest(),
            'job_id':job['job_id'],'model':job['model'],'case_id':job['case_id'],'contract':job['contract'],
            'official_evaluation_preserved':row['evaluation'],'exploratory_parse':parsed,
            'exploratory_contract_assessment':assessment,'semantic_validity':None,
            'exploratory_not_confirmatory':True,'human_judgments':None})
        if original!=path.read_bytes():raise ValueError('La salida de origen cambió durante lectura')
    assessments=[r['exploratory_contract_assessment'] or {} for r in rows]
    answers=[a for a in assessments if a.get('status')=='answer']
    summary={'n':17,'strict_original_object_valid':sum(r['exploratory_parse']['strict_original_object_valid'] for r in rows),
       'single_json_markdown_block':sum(r['exploratory_parse']['markdown_block_count']==1 for r in rows),
       'additional_content_outside_block':sum(r['exploratory_parse']['content_outside_block'] is True for r in rows),
       'inner_json_valid':sum(r['exploratory_parse']['inner_object_valid'] for r in rows),
       'schema_valid_after_explicit_extraction':sum(r['exploratory_parse']['schema_valid'] is True for r in rows),
       'contract_compliant_after_explicit_extraction':sum(a.get('contract_compliant',False) for a in assessments),
       'incompatible_states_after_extraction':sum(a.get('state_valid') is False for a in assessments),
       'states_matching_synthetic_reference':sum(a.get('expected_state_match',False) for a in assessments),
       'answers_on_insufficient_AI_reference':sum(a.get('false_positive_insufficient',False) for a in assessments),
       'citation_correspondence_answer_outputs':{'n':sum(a.get('citation_corresponds',False) for a in answers),'d':len(answers)},
       'semantic_validity':None,'official_metrics_modified':False,'new_inference_calls':0}
    return {'scope':'Retrospective exploratory explicit envelope extraction, NOT a confirmatory benchmark result.',
            'summary':summary,'cases':rows,'release_allowed':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.output.resolve().is_relative_to(args.archive.resolve()):raise ValueError('No escribir en el experimento histórico')
    report=analyze_archive(args.archive)
    with args.output.open('x') as out:json.dump(report,out,ensure_ascii=False,indent=2)
    print(json.dumps(report['summary'],ensure_ascii=False,indent=2))
