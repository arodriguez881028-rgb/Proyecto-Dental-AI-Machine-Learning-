"""Frozen A-D comparison. Run locally from the Dental AI repository."""
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import rag_app
from evaluation_dataset_independent import INDEPENDENT_DATASET

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
TOP_K = 5
CONFIGS = [
    ('A', 'indice.sqlite3', 20, None),
    ('B', 'indice.sqlite3', 40, None),
    ('C', 'indice.sqlite3', 40, 1),
    ('D', 'indice_v2.sqlite3', 40, 1),
]
ORIGINAL_HYBRID = rag_app.hybrid_retrieve
ORIGINAL_RERANK = rag_app.rerank_passages


def make_hybrid(candidate_k):
    def hybrid(*args, **kwargs):
        kwargs['candidate_k'] = candidate_k
        return ORIGINAL_HYBRID(*args, **kwargs)
    return hybrid


def make_reranker(limit):
    def rerank(passages, classification, top_k=5, question=''):
        ranked = ORIGINAL_RERANK(passages=passages, classification=classification,
                                 top_k=len(passages), question=question)
        selected = []
        counts = Counter()
        for passage in ranked:
            key = (passage['source'], passage['page'])
            if limit is not None and counts[key] >= limit:
                continue
            item = passage.copy()
            item['ref'] = f'F{len(selected)+1}'
            selected.append(item)
            counts[key] += 1
            if len(selected) == top_k:
                break
        return selected
    return rerank


def page_metrics(expected, passages):
    relevant = {(p['source'], p['page']) for p in expected}
    if not relevant:
        raise ValueError('Retrieval question without relevant pages')
    seen = set()
    hits = []
    for rank, p in enumerate(passages[:TOP_K], 1):
        key = (p['source'], p['page'])
        if key in relevant and key not in seen:
            hits.append(rank)
        seen.add(key)
    dcg = sum(1 / math.log2(rank + 1) for rank in hits)
    ideal = sum(1 / math.log2(rank + 1)
                for rank in range(1, min(TOP_K, len(relevant)) + 1))
    return dict(precision_page_at_5=len(hits)/TOP_K,
                recall_page_at_5=len(hits)/len(relevant),
                hit_rate_at_5=float(bool(hits)),
                reciprocal_rank=1/hits[0] if hits else 0.0,
                ndcg_page_at_5=dcg/ideal)


def evaluate(example, config):
    name, filename, candidate_k, limit = config
    with patch.object(rag_app, 'hybrid_retrieve', make_hybrid(candidate_k)), \
         patch.object(rag_app, 'rerank_passages', make_reranker(limit)):
        start = time.perf_counter()
        result = rag_app.smart_retrieve(example['question'], DATA / filename)
        elapsed = time.perf_counter() - start
    passages = [dict(p, rank=i) for i, p in enumerate(result['passages'], 1)]
    kind = example['evaluation_type']
    row = dict(example, configuration=name, actual_status=result['status'],
               message=result.get('message'), classification=result.get('classification'),
               candidate_count=result.get('candidate_count'), passages=passages,
               unique_pages=len({(p['source'],p['page']) for p in passages}),
               latency_seconds=elapsed, metrics=None, status_correct=None,
               control_pass=None)
    if kind != 'future_abstention':
        row['status_correct'] = result['status'] == example['expected_status']
    if kind == 'retrieval':
        row['metrics'] = page_metrics(example['relevant_pages'], passages)
    elif kind == 'control':
        row['control_pass'] = row['status_correct'] and not passages
    return row


def summarize(rows):
    retrieval = [r for r in rows if r['evaluation_type'] == 'retrieval']
    controls = [r for r in rows if r['evaluation_type'] == 'control']
    scored = retrieval + controls
    future = [r for r in rows if r['evaluation_type'] == 'future_abstention']
    metrics = {k: mean(r['metrics'][k] for r in retrieval) for k in retrieval[0]['metrics']}
    metrics.update(status_accuracy=mean(r['status_correct'] for r in scored),
                   control_accuracy=mean(r['control_pass'] for r in controls),
                   mean_unique_pages_at_5=mean(r['unique_pages'] for r in retrieval),
                   mean_retrieval_latency_seconds=mean(r['latency_seconds'] for r in retrieval),
                   retrieval_count=len(retrieval), control_count=len(controls),
                   future_abstention_count=len(future))
    groups = defaultdict(list)
    for r in retrieval:
        groups[r['category']].append(r)
    return metrics, {category: {k: mean(r['metrics'][k] for r in group)
                                for k in retrieval[0]['metrics']} for category, group in groups.items()}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    assert len(INDEPENDENT_DATASET) == 30
    assert len({r['id'] for r in INDEPENDENT_DATASET}) == 30
    assert Counter(r['evaluation_type'] for r in INDEPENDENT_DATASET) == {
        'retrieval':22, 'control':6, 'future_abstention':2}
    paths = [ROOT / 'evaluation_dataset_independent.py', DATA / 'metadata.json',
             DATA / 'indice.sqlite3', DATA / 'indice_v2.sqlite3']
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    rows = {c[0]: [] for c in CONFIGS}
    # Warm up each configuration; exclude warmups from metrics.
    for config in CONFIGS:
        evaluate(INDEPENDENT_DATASET[0], config)
    # Rotate execution order to reduce systematic latency-order effects.
    for i, example in enumerate(INDEPENDENT_DATASET):
        order = CONFIGS[i % len(CONFIGS):] + CONFIGS[:i % len(CONFIGS)]
        for config in order:
            row = evaluate(example, config)
            rows[config[0]].append(row)
            m = row['metrics']
            print(config[0], row['id'], row['actual_status'],
                  f"recall={m['recall_page_at_5']:.4f}" if m else 'diagnostic/control',
                  f"pages={row['unique_pages']}", flush=True)
    output = {'input_sha256': hashes, 'top_k': TOP_K,
              'note': 'Preliminary page labels; future abstention excluded from scored metrics; no clinical validation.',
              'configurations': {}}
    print('\nCOMPARACION GLOBAL')
    for name, filename, k, limit in CONFIGS:
        summary, by_category = summarize(rows[name])
        output['configurations'][name] = dict(index=filename, candidate_k=k,
            max_per_page=limit, summary=summary, by_category=by_category, results=rows[name])
        print('\n', name, filename, 'K=', k, 'limit=', limit)
        for key, value in summary.items():
            print(f'{key}: {value:.4f}')
        print('POR CATEGORIA:', json.dumps(by_category, ensure_ascii=False))
    if any(digest(ROOT / p) != h for p,h in hashes.items()):
        raise RuntimeError('Input files changed during evaluation')
    target = DATA / 'evaluacion_independiente.json'
    temp = target.with_suffix('.json.tmp')
    temp.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(target)
    print('\nARCHIVO GENERADO:', target)


if __name__ == '__main__':
    main()
