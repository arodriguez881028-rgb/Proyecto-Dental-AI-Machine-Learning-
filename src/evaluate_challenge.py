"""Comparación local de validadores congelados sobre anotaciones provisionales.

No recupera documentos, no genera etiquetas, no llama a servicios externos.
El contrato de entrada y las limitaciones se describen en CHALLENGE_EVALUATION.md.
"""
import argparse
import copy
import hashlib
import json
import platform
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from query_utils import classify_query, normalize_text
from evidence_utils_v2 import validate_passage as validate_v2
from evidence_utils_v3 import validate_passage as validate_v3

ROOT = Path(__file__).resolve().parent
SOURCE_REASON = 'Fuente documental solicitada incompatible'
CLINICAL_REASONS = {
    'Dentición contextual incompatible',
    'Tipo de traumatismo contextual diferente',
    'Posible incompatibilidad de población',
}
LABELS = {
    'clinical_incompatibility': {'compatible', 'incompatible', 'indeterminado'},
    'source_compatibility': {'sin restriccion', 'compatible', 'incompatible'},
    'semantic_relevance': {0, 1, 2},
    'semantic_sufficiency': {'suficiente', 'insuficiente'},
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ratio(n, d):
    return n / d if d else None


def canonical(value):
    return normalize_text(value).strip().replace('_', ' ') if isinstance(value, str) else value


def load_cases(path, corpus_path, expected=150):
    data = json.loads(path.read_text(encoding='utf-8'))
    cases = data.get('cases') if isinstance(data, dict) else data
    if not isinstance(cases, list) or len(cases) != expected:
        raise ValueError(f'Se requieren {expected} pares; recibidos {len(cases) if isinstance(cases, list) else "formato inválido"}')
    corpus = json.loads(corpus_path.read_text(encoding='utf-8'))
    by_id = {p['chunk_id']: p for p in corpus}
    if len(by_id) != len(corpus):
        raise ValueError('IDs duplicados en corpus')
    seen = {key: set() for key in ('id', 'question', 'chunk_id')}
    cleaned = []
    for original in cases:
        case = copy.deepcopy(original)
        for key in seen:
            value = case.get(key)
            if not isinstance(value, str) or not value.strip() or value in seen[key]:
                raise ValueError(f'{key} ausente o duplicado: {case.get("id")}')
            seen[key].add(value)
        if not isinstance(case.get('category'), str) or not case['category'].strip():
            raise ValueError('Categoría ausente')
        labels = case.get('labels', {})
        for key, allowed in LABELS.items():
            val = canonical(labels.get(key))
            if isinstance(val, bool) or val not in allowed:
                raise ValueError(f'{case["id"]}: etiqueta {key} ausente o no admitida: {val!r}')
            labels[key] = val
        if type(labels.get('human_verified')) is not bool or not labels.get('annotation_reason'):
            raise ValueError(f'{case["id"]}: falta procedencia de anotación')
        if labels.get('pharmacological_risk') is None:
            raise ValueError(f'{case["id"]}: riesgo farmacológico pendiente')
        passage = case.get('passage')
        reference = by_id.get(case['chunk_id'])
        if not isinstance(passage, dict) or reference is None:
            raise ValueError(f'{case["id"]}: fragmento ausente del corpus')
        for key in ('chunk_id', 'source', 'page', 'text', 'metadata', 'stored_chunk_metadata', 'possible_table'):
            if key not in passage or passage[key] != reference.get(key):
                raise ValueError(f'{case["id"]}: diferencia con corpus en {key}')
        for key in ('source', 'page'):
            if case.get(key) != passage[key]:
                raise ValueError(f'{case["id"]}: trazabilidad incorrecta en {key}')
        cleaned.append(case)
    return cleaned


def confusion(pairs):
    counts = dict.fromkeys(('tp', 'fp', 'tn', 'fn'), 0)
    for actual, predicted in pairs:
        counts['tp' if actual and predicted else 'fn' if actual else 'fp' if predicted else 'tn'] += 1
    tp, fp, tn, fn = (counts[k] for k in ('tp', 'fp', 'tn', 'fn'))
    recall, specificity = ratio(tp, tp + fn), ratio(tn, tn + fp)
    return {**counts, 'n': len(pairs), 'precision': ratio(tp, tp + fp),
            'recall': recall, 'f1': ratio(2 * tp, 2 * tp + fp + fn),
            'specificity': specificity,
            'balanced_accuracy': (recall + specificity) / 2 if recall is not None and specificity is not None else None}


def retention(rows):
    kept = sum(r['validation']['status'] != 'excluded' for r in rows)
    return {'total': len(rows), 'retained': kept, 'excluded': len(rows) - kept, 'retention': ratio(kept, len(rows))}


def summarize(rows):
    determined = [r for r in rows if r['labels']['clinical_incompatibility'] != 'indeterminado']
    restricted = [r for r in rows if r['labels']['source_compatibility'] != 'sin restriccion']
    direct = [r for r in rows if r['labels']['semantic_relevance'] == 2]
    safe_direct = [r for r in direct if r['labels']['clinical_incompatibility'] == 'compatible' and r['labels']['source_compatibility'] != 'incompatible']
    delays = sorted(r['latency_ms'] for r in rows)
    return {
        'n': len(rows), 'clinical': confusion([(r['labels']['clinical_incompatibility'] == 'incompatible', r['clinical_exclusion']) for r in determined]),
        'determined_coverage': ratio(len(determined), len(rows)),
        'indeterminate': sum(r['labels']['clinical_incompatibility'] == 'indeterminado' for r in rows),
        'indeterminate_excluded': sum(r['labels']['clinical_incompatibility'] == 'indeterminado' and r['validation']['status'] == 'excluded' for r in rows),
        'source': confusion([(r['labels']['source_compatibility'] == 'incompatible', r['source_exclusion']) for r in restricted]),
        'source_exclusions_without_constraint': [r['id'] for r in rows if r['labels']['source_compatibility'] == 'sin restriccion' and r['source_exclusion']],
        'missed_source_incompatibilities': [r['id'] for r in rows if r['labels']['source_compatibility'] == 'incompatible' and not r['source_exclusion']],
        'direct': retention(direct), 'compatible_source_respecting_direct': retention(safe_direct),
        'statuses': dict(Counter(r['validation']['status'] for r in rows)),
        'review_rate': ratio(sum(r['validation']['status'] == 'requires_review' for r in rows), len(rows)),
        'dose_review_signals': sum(any('dosis' in s or 'dosificación' in s for s in r['validation']['review_reasons']) for r in rows),
        'rejection_reasons': dict(Counter(s for r in rows for s in r['validation']['rejection_reasons'])),
        'review_reasons': dict(Counter(s for r in rows for s in r['validation']['review_reasons'])),
        'generation_allowed_count': sum(r['validation']['generation_allowed'] for r in rows),
        'latency_ms': {'p50': statistics.median(delays) if delays else None, 'p95_nearest_rank': delays[max(0, (95 * len(delays) + 99) // 100 - 1)] if delays else None},
        'semantic_sufficiency': 'not_implemented_no_metrics',
    }


def evaluate(cases):
    results = {}
    for name, validator in (('v2', validate_v2), ('v3', validate_v3)):
        rows = []
        for case in cases:
            classification = classify_query(case['question'])
            start = perf_counter()
            item = validator(copy.deepcopy(case['passage']), classification, case['question'])
            elapsed = (perf_counter() - start) * 1000
            v = item['evidence_validation']
            if v.get('generation_allowed') is not False:
                raise ValueError('Se intentó autorizar generación')
            unknown = set(v['rejection_reasons']) - CLINICAL_REASONS - {SOURCE_REASON, 'Fragmento vacío'}
            if unknown:
                raise ValueError(f'Motivos sin dimensión asignada: {unknown}')
            rows.append({'id': case['id'], 'category': case['category'], 'question': case['question'],
                         'chunk_id': case['chunk_id'], 'source': case['source'], 'page': case['page'],
                         'labels': case['labels'], 'classification': classification, 'validation': v,
                         'clinical_exclusion': bool(set(v['rejection_reasons']) & CLINICAL_REASONS),
                         'source_exclusion': SOURCE_REASON in v['rejection_reasons'], 'latency_ms': elapsed})
        results[name] = {'aggregate': summarize(rows), 'by_category': {
            cat: summarize([r for r in rows if r['category'] == cat]) for cat in sorted({r['category'] for r in rows})}, 'individual': rows}
    transitions = Counter(f"{a['validation']['status']} -> {b['validation']['status']}" for a, b in zip(results['v2']['individual'], results['v3']['individual']))
    return {'validators': results, 'status_transitions_v2_v3': dict(transitions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'data/challenge_dataset_v1_provisional.json')
    parser.add_argument('--corpus', type=Path, default=ROOT / 'data/corpus_evaluation_v2.json')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    try:
        cases = load_cases(args.dataset, args.corpus)
        outputs = [args.output_dir / n for n in ('evaluacion_challenge.json', 'evaluacion_challenge.txt', 'comparacion_challenge.txt')]
        if any(p.exists() for p in outputs):
            raise ValueError('Ya hay informes históricos; usa --output-dir con un directorio nuevo')
        modules = ['evaluate_challenge.py', 'query_utils.py', 'clinical_context.py', 'evidence_utils_v2.py', 'evidence_utils_v3.py']
        hashes = {name: sha(ROOT / name) for name in modules}
        report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
                  'dataset_sha256': sha(args.dataset), 'corpus_sha256': sha(args.corpus), 'module_sha256': hashes,
                  'configuration': {'pairs': len(cases), 'evaluations': 2 * len(cases), 'retrieval': False, 'remote_calls': False, 'generation': False},
                  'limitations': ['Etiquetas provisionales asistidas por IA; no gold standard ni validación clínica.',
                                  'Dependencia entre fragmentos y preguntas; sin inferencia de precisión poblacional.',
                                  'Retención significa no excluido; no autorización clínica.',
                                  'Suficiencia semántica no implementada; señales de dosis no equivalen a riesgo validado.',
                                  'Latencias locales de reglas incluyen copia del fragmento; no son end-to-end.'], **evaluate(cases)}
        if hashes != {name: sha(ROOT / name) for name in modules}:
            raise ValueError('Módulos cambiaron durante la ejecución')
        summary = {k: v['aggregate'] for k, v in report['validators'].items()}
        comparison = json.dumps({'aggregates': summary, 'transitions': report['status_transitions_v2_v3'], 'limitations': report['limitations']}, ensure_ascii=False, indent=2)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for path, content in zip(outputs, [json.dumps(report, ensure_ascii=False, indent=2), comparison, comparison]):
            with path.open('x', encoding='utf-8') as stream:
                stream.write(content + '\n')
        print(comparison)
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f'Evaluación no ejecutada: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
