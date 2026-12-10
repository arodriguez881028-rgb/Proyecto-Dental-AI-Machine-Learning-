"""Experimento A/B archivados + C juez local + D ablation, con checkpoints."""
import hashlib
import json
import resource
import statistics
from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
from urllib.request import urlopen
from evaluate_challenge import confusion
from evidence_utils_v3 import validate_passage
from query_utils import classify_query
from semantic_evaluators import OllamaJudge, hybrid_decision, JUDGE_SYSTEM

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'data/experimentos/semantic_20261205'


def summarize(rows):
    pairs = [(r['expected'] == 'suficiente', r['prediction']['status'] == 'sufficient') for r in rows]
    determined = [r for r in rows if r['prediction']['status'] != 'unknown']
    selective = confusion([(r['expected'] == 'suficiente', r['prediction']['status'] == 'sufficient') for r in determined])
    global_metrics = confusion(pairs)
    sufficient = global_metrics['tp'] + global_metrics['fp']
    from collections import Counter
    delays = sorted(r['latency_ms'] for r in rows)
    return {'n': len(rows), 'statuses': dict(Counter(r['prediction']['status'] for r in rows)),
            'coverage': len(determined)/len(rows), 'abstention_rate': 1-len(determined)/len(rows),
            'global_unknown_as_non_sufficient': global_metrics, 'selective_decided_only': selective,
            'selective_risk': (selective['fp']+selective['fn'])/len(determined) if determined else None,
            'risk_among_sufficient': global_metrics['fp']/sufficient if sufficient else None,
            'false_sufficient_rate_among_insufficient': global_metrics['fp']/(global_metrics['fp']+global_metrics['tn']),
            'false_sufficient_ids': [r['id'] for r in rows if r['expected'] != 'suficiente' and r['prediction']['status'] == 'sufficient'],
            'latency_ms': {'p50': statistics.median(delays), 'p95_nearest_rank': delays[(95*len(delays)+99)//100-1]},
            'contradiction_detection': {'evaluated': False, 'reason': 'Challenge sin etiquetas de contradicción textual; no sustituir por incompatibilidad clínica'},
            'errors': sum('error' in r['prediction'] for r in rows)}


def main():
    global OUT
    from experiment_paths import output_directory
    OUT=output_directory(OUT)
    if (OUT/'semantic_comparison.json').exists():raise FileExistsError('Usa --output-dir con un directorio nuevo')
    dataset = ROOT / 'data/challenge_dataset_v1_provisional.json'
    cases = json.loads(dataset.read_text())['cases']
    archived = json.loads((ROOT / 'data/evaluacion_suficiencia_experimental.json').read_text())
    judge = OllamaJudge()
    run_hash = hashlib.sha256((JUDGE_SYSTEM+dataset.read_text()).encode()).hexdigest()
    checkpoint = OUT / 'judge_checkpoint.jsonl'
    existing = [json.loads(line) for line in checkpoint.read_text().splitlines()] if checkpoint.exists() else []
    if any(r['run_sha256'] != run_hash for r in existing):
        raise ValueError('Checkpoint de otra configuración')
    cached = {r['id']:r for r in existing}
    c_rows, d_rows = [], []
    for i, case in enumerate(cases):
        p = validate_passage(case['passage'], classify_query(case['question']), case['question'])
        if case['id'] in cached:
            row = cached[case['id']]
        else:
            start = perf_counter()
            prediction = judge.assess(case['question'], [p])
            row = {'id': case['id'], 'expected': case['labels']['semantic_sufficiency'], 'prediction': prediction,
                   'latency_ms': (perf_counter()-start)*1000, 'run_sha256': run_hash}
            with checkpoint.open('a') as stream:
                stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        c_rows.append(row)
        d_rows.append({**row, 'prediction': hybrid_decision(row['prediction'], [p])})
        if (i+1)%10 == 0:
            print(f'Juez local: {i+1}/{len(cases)}',flush=True)
    methods = {}
    for name, old in [('A_conservative','operational_unknown'), ('B_components','experimental_components')]:
        rows = [{'id':r['id'],'expected':r['expected_provisional'],'prediction':r['prediction'],'latency_ms':r['latency_ms']} for r in archived['candidates'][old]['individual']]
        methods[name]={'summary':summarize(rows),'individual':rows,'provenance':'archived_previous_experiment_not_recomputed'}
    for name, rows in [('C_local_judge',c_rows),('D_hybrid',d_rows)]:
        methods[name]={'summary':summarize(rows),'individual':rows}
    with urlopen('http://localhost:11434/api/ps',timeout=5) as response:
        ollama = json.load(response)
    report = {'created_utc':datetime.now(timezone.utc).isoformat(),'run_sha256':run_hash,
              'dataset_sha256':hashlib.sha256(dataset.read_bytes()).hexdigest(),
              'module_sha256':{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['semantic_evaluators.py','run_semantic_experiment.py','evidence_utils_v2.py','evidence_utils_v3.py','query_utils.py']},
              'memory':{'python_peak_rss_bytes_macos':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'ollama_loaded_models':ollama,'note':'Procesos distintos; no sumar como memoria total del sistema ni confundir size_vram con RSS.'},
              'methods':methods,'limitations':['Labels provisionales IA, no validación clínica. Sin tuning sobre holdout.',
                  'El juez solo devuelve una categoría; no genera recomendaciones ni autoriza generación.',
                  'D reutiliza C más un veto de compatibilidad/tablas: latencia C, no segundo modelo.',
                  'Riesgo selectivo = errores binarios entre decididos; riesgo sufficient = 1-precision.',
                  'NLI se evalúa separadamente con afirmaciones declarativas, nunca pregunta como hipótesis factual.']}
    with (OUT/'semantic_comparison.json').open('x') as stream:json.dump(report,stream,ensure_ascii=False,indent=2)
    print(json.dumps({name:method['summary'] for name,method in methods.items()},ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':main()
