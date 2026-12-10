"""Una comparación de suficiencia experimental; no entrena ni ajusta reglas."""
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from evaluate_challenge import confusion
from evidence_utils_v3 import validate_passage
from query_utils import classify_query
from semantic_sufficiency import assess_sufficiency
from semantic_sufficiency_experimental import assess_components

ROOT = Path(__file__).resolve().parent


def main():
    dataset = ROOT / 'data/challenge_dataset_v1_provisional.json'
    cases = json.loads(dataset.read_text())['cases']
    output = {}
    for name, assess in [('operational_unknown', assess_sufficiency), ('experimental_components', assess_components)]:
        rows = []
        for case in cases:
            p = validate_passage(case['passage'], classify_query(case['question']), case['question'])
            start = perf_counter()
            result = assess(case['question'], [p])
            rows.append({'id': case['id'], 'expected_provisional': case['labels']['semantic_sufficiency'],
                         'prediction': result, 'latency_ms': (perf_counter()-start)*1000})
        decided = [r for r in rows if r['prediction']['status'] != 'unknown']
        all_pairs = [(r['expected_provisional'] == 'suficiente', r['prediction']['status'] == 'sufficient') for r in rows]
        decided_pairs = [(r['expected_provisional'] == 'suficiente', r['prediction']['status'] == 'sufficient') for r in decided]
        output[name] = {'n': len(rows), 'statuses': dict(Counter(r['prediction']['status'] for r in rows)),
                        'decision_coverage': len(decided)/len(rows),
                        'binary_with_unknown_as_abstention': confusion(all_pairs),
                        'selective_binary_decided_only': confusion(decided_pairs),
                        'false_sufficient_ids': [r['id'] for r in rows if r['expected_provisional'] != 'suficiente' and r['prediction']['status'] == 'sufficient'],
                        'individual': rows}
    files = ['semantic_sufficiency.py', 'semantic_sufficiency_experimental.py', 'evaluate_semantic_candidates.py', 'query_utils.py', 'evidence_utils_v2.py', 'evidence_utils_v3.py', 'clinical_context.py']
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'dataset_sha256': hashlib.sha256(dataset.read_bytes()).hexdigest(),
              'module_sha256': {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
              'limitations': ['Labels asistidos por IA; no gold standard. Challenge ya usado en desarrollo de validación.',
                              'Una ejecución, reglas fijadas antes de ver resultados, sin búsqueda de umbrales.',
                              'No demuestra generalización ni entailment; ES/EN, sinónimos y condiciones son limitaciones.',
                              'Unknown se presenta explícitamente; también se muestran métricas selectivas con su cobertura.',
                              'La variante experimental nunca habilita generación ni se conecta a la guarda.'], 'candidates': output}
    out = ROOT / 'data/evaluacion_suficiencia_experimental.json'
    with out.open('x') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k:{a:b for a,b in v.items() if a!='individual'} for k,v in output.items()},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
