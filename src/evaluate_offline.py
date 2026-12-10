"""Evalúa cobertura conservadora y guardas sobre el challenge, sin generación."""
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from semantic_sufficiency import assess_sufficiency
from generation_guard import decide_generation
from evidence_utils_v3 import validate_passage
from query_utils import classify_query

ROOT = Path(__file__).resolve().parent


def main():
    path = ROOT / 'data/challenge_dataset_v1_provisional.json'
    cases = json.loads(path.read_text())['cases']
    rows = []
    for case in cases:
        start = perf_counter()
        p = validate_passage(case['passage'], classify_query(case['question']), case['question'])
        p['ref'] = 'F1'
        suff = assess_sufficiency(case['question'], [p])
        guard = decide_generation(case['question'], [p])
        rows.append({'id': case['id'], 'labels': case['labels'], 'sufficiency': suff,
                     'guard': guard, 'latency_ms': (perf_counter()-start)*1000})
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'dataset_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
              'modules_sha256': {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in ['evaluate_offline.py', 'semantic_sufficiency.py', 'generation_guard.py', 'evidence_utils_v3.py', 'evidence_utils_v2.py', 'clinical_context.py', 'query_utils.py']},
              'n': len(rows), 'sufficiency_statuses': dict(Counter(r['sufficiency']['status'] for r in rows)),
              'sufficiency_decision_coverage': sum(r['sufficiency']['status'] != 'unknown' for r in rows)/len(rows),
              'generation_allowed_count': sum(r['guard']['generation_allowed'] for r in rows),
              'abstention_reasons': dict(Counter(r['guard']['reason'] for r in rows)),
              'limitations': ['No se mide acierto semántico al responder unknown: cobertura cero debe interpretarse como capacidad pendiente.',
                              'No hay adjudicaciones humanas en el corpus. No se fabrican para habilitar generación.',
                              'Abstenerse siempre no demuestra utilidad ni precisión de abstención.',
                              'No se evalúa generación real, groundedness, hallucination rate ni coste remoto.',
                              'Esta evaluación usa pares ya dados: no es end-to-end con retrieval.'], 'individual': rows}
    target = ROOT / 'data/evaluacion_offline_guard.json'
    with target.open('x') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k:v for k,v in report.items() if k != 'individual'},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
