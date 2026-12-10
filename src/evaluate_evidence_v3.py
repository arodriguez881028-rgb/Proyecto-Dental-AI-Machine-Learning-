"""Retrospective evaluation of evidence_utils; no retrieval or generation."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from hashlib import sha256

from evidence_utils_v3 import validate_evidence


def ratio(n, d):
    return n / d if d else None


def summarize(rows):
    direct = [r for r in rows if r['relevance'] == 2]
    incompatible = [r for r in rows if r['incompatible'] == 1]
    excluded = [r for r in rows if r['status'] == 'excluded']
    groups = defaultdict(list)
    for r in rows:
        groups[r['id']].append(r)
    hits_before = sum(any(r['relevance'] == 2 for r in g) for g in groups.values())
    hits_after = sum(any(r['relevance'] == 2 and r['status'] != 'excluded' for r in g) for g in groups.values())
    return {
        'queries': len(groups), 'chunks': len(rows),
        'statuses': dict(Counter(r['status'] for r in rows)),
        'direct_total': len(direct),
        'direct_excluded': sum(r['status'] == 'excluded' for r in direct),
        'direct_not_excluded': sum(r['status'] != 'excluded' for r in direct),
        'direct_retention': ratio(sum(r['status'] != 'excluded' for r in direct), len(direct)),
        'direct_candidates': sum(r['status'] == 'candidate' for r in direct),
        'incompatible_total': len(incompatible),
        'incompatible_excluded': sum(r['status'] == 'excluded' for r in incompatible),
        'incompatible_exclusion_rate': ratio(sum(r['status'] == 'excluded' for r in incompatible), len(incompatible)),
        'incompatible_not_excluded': sum(r['status'] != 'excluded' for r in incompatible),
        'incompatible_candidates': sum(r['status'] == 'candidate' for r in incompatible),
        'exclusion_precision_for_incompatibility': ratio(sum(r['incompatible'] == 1 for r in excluded), len(excluded)),
        'direct_query_hits_before': hits_before,
        'direct_query_hits_after_exclusion': hits_after,
        'direct_query_hit_rate_after_exclusion': ratio(hits_after, len(groups)),
        'rejection_reasons': dict(Counter(s for r in rows for s in r['rejection_reasons'])),
        'review_reasons': dict(Counter(s for r in rows for s in r['review_reasons'])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=Path('data/auditoria_evidencia_AD_final.csv'))
    parser.add_argument('--benchmark', type=Path, default=Path('data/evaluacion_independiente_enriched.json'))
    parser.add_argument('--output', type=Path, default=Path('data/evaluacion_evidencia_v3.json'))
    args = parser.parse_args()
    with args.csv.open(encoding='utf-8-sig', newline='') as f:
        annotations = list(csv.DictReader(f))
    benchmark = json.loads(args.benchmark.read_text(encoding='utf-8'))
    labels = {}
    for row in annotations:
        key = (row['configuration'], row['id'], int(row['rank']))
        if key in labels or row['relevance'] not in {'0','1','2'} or row['incompatible'] not in {'0','1'}:
            raise ValueError(f'Duplicate or incomplete annotation: {key}')
        labels[key] = row
    evaluated, used, queries = [], set(), []
    for config in ('A','D'):
        for result in benchmark['configurations'][config]['results']:
            passages = result['passages']
            if result['evaluation_type'] == 'control':
                if passages:
                    raise ValueError('Unexpected passages for control')
                continue
            if config == 'D' and any(not p.get('stored_chunk_metadata') or not p.get('chunk_id') for p in passages):
                raise ValueError('V2 benchmark lacks enriched metadata')
            validation = validate_evidence(passages, result['classification'], question=result['question'])
            if validation['generation_allowed'] is not False:
                raise ValueError('Generation must remain disabled')
            queries.append({'configuration': config, 'id': result['id'], 'evaluation_type': result['evaluation_type'], 'generation_allowed': False, 'semantic_sufficiency': validation['semantic_sufficiency']})
            for group in ('candidates','excluded','requires_review'):
                for passage in validation[group]:
                    key = (config, result['id'], int(passage['rank']))
                    row = labels[key]
                    if key in used or passage['source'] != row['source'] or int(passage['page']) != int(row['page']) or passage['text'] != row['text'] or result['question'] != row['question'] or result['evaluation_type'] != row['evaluation_type']:
                        raise ValueError(f'Benchmark/CSV mismatch: {key}')
                    used.add(key)
                    v = passage['evidence_validation']
                    if v['generation_allowed'] is not False:
                        raise ValueError('Passage unexpectedly authorized')
                    evaluated.append({'configuration': config, 'id': result['id'], 'category': row['category'], 'evaluation_type': row['evaluation_type'], 'rank': key[2], 'source': row['source'], 'page': int(row['page']), 'relevance': int(row['relevance']), 'incompatible': int(row['incompatible']), 'annotation_reason': row['reason'], **v})
    if used != set(labels) or len(used) != 240:
        raise ValueError(f'Expected exactly 240 matched annotations; got {len(used)}')
    report = {'note': 'Retrospective AI-assisted labels; not independent safety validation. Not excluded does not mean approved. No generation.', 'input_sha256': {str(p): sha256(p.read_bytes()).hexdigest() for p in (args.csv,args.benchmark,Path(__file__),Path(__file__).with_name('evidence_utils_v3.py'),Path(__file__).with_name('evidence_utils_v2.py'),Path(__file__).with_name('clinical_context.py'))}, 'configurations': {}, 'queries': queries, 'details': evaluated}
    for config in ('A','D'):
        docs = [r for r in evaluated if r['configuration']==config and r['evaluation_type']=='retrieval']
        challenges = [r for r in evaluated if r['configuration']==config and r['evaluation_type']=='future_abstention']
        report['configurations'][config] = {'retrieval': summarize(docs), 'future_abstention': summarize(challenges), 'by_category': {cat: summarize([r for r in docs if r['category']==cat]) for cat in sorted({r['category'] for r in docs})}}
        print(config, json.dumps(report['configurations'][config]['retrieval'], ensure_ascii=False, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Saved: {args.output}')


if __name__ == '__main__':
    main()
