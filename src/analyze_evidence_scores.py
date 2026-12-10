"""Exploratory score audit; no model calls or production threshold selection."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


def auc(rows, field):
    pos = [r[field] for r in rows if r['relevance'] == 2]
    neg = [r[field] for r in rows if r['relevance'] != 2]
    if not pos or not neg:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos)*len(neg))


def analyze(rows, field):
    direct = [r for r in rows if r['relevance'] == 2]
    queries = {r['id'] for r in rows if r['evaluation_type'] == 'retrieval'}
    challenges = {r['id'] for r in rows if r['evaluation_type'] == 'future_abstention'}
    distribution = {}
    for label in (0, 1, 2):
        scores = [r[field] for r in rows if r['relevance'] == label]
        distribution[str(label)] = dict(count=len(scores), minimum=min(scores), median=median(scores), maximum=max(scores)) if scores else dict(count=0)
    sweep = []
    for threshold in (.60,.65,.70,.75,.80,.85,.90):
        kept = [r for r in rows if r[field] >= threshold]
        good = [r for r in kept if r['relevance'] == 2]
        bad = [r for r in kept if r['incompatible'] == 1]
        hits = len({r['id'] for r in good} & queries)
        sweep.append(dict(threshold=threshold, retained=len(kept), direct=len(good), incompatible=len(bad), direct_retention=len(good)/len(direct) if direct else None, direct_precision=len(good)/len(kept) if kept else None, document_query_hits=hits, document_query_hit_rate=hits/len(queries) if queries else None, challenge_queries_with_retained_chunks=len({r['id'] for r in kept}&challenges)))
    return dict(auc=auc(rows,field),distribution=distribution,threshold_sweep=sweep)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv',type=Path,default=Path('data/auditoria_evidencia_AD_final.csv'))
    parser.add_argument('--output',type=Path,default=Path('data/analisis_scores_evidencia.json'))
    args=parser.parse_args()
    with args.csv.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    if not rows: raise ValueError('CSV empty')
    seen=set()
    for r in rows:
        key=(r['configuration'],r['id'],r['rank'])
        if key in seen: raise ValueError(f'Duplicate row: {key}')
        seen.add(key)
        for field in ('relevance','incompatible'):
            r[field]=int(r[field])
        if r['relevance'] not in (0,1,2) or r['incompatible'] not in (0,1): raise ValueError(f'Invalid label: {key}')
        for field in ('cosine','rerank_score'):
            r[field]=float(r[field])
            if not math.isfinite(r[field]): raise ValueError(f'Invalid score: {key}')
    report={'note':'Exploratory, AI-assisted labels; retrieved chunks only; thresholds not validated; no clinical authorization.', 'records':len(rows),'configurations':{}}
    for config in sorted({r['configuration'] for r in rows}):
        subset=[r for r in rows if r['configuration']==config]
        report['configurations'][config]={field:analyze(subset,field) for field in ('cosine','rerank_score')}
        for field,result in report['configurations'][config].items():
            print(config,field,'ROC-AUC:',result['auc'])
            for row in result['threshold_sweep']: print(row)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Saved:',args.output)

if __name__=='__main__':
    main()
