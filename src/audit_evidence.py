"""Offline human evidence audit. No retrieval or model calls."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from math import log2

FIELDS = ['id','configuration','category','evaluation_type','question',
          'expected_evidence','rank','source','page','page_hit','cosine',
          'rerank_score','text','relevance','incompatible','reason']

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def build_rows(report, configs):
    rows = []
    for config in configs:
        for r in report['configurations'][config]['results']:
            if r['evaluation_type'] == 'control':
                continue
            pages = {(p['source'], p['page']) for p in r['relevant_pages']}
            for p in r['passages']:
                rows.append(dict(id=r['id'], configuration=config,
                    category=r['category'], evaluation_type=r['evaluation_type'],
                    question=r['question'], expected_evidence=r['expected_evidence'],
                    rank=p['rank'], source=p['source'], page=p['page'],
                    page_hit=int((p['source'],p['page']) in pages),
                    cosine=p['score'], rerank_score=p['rerank_score'], text=p['text'],
                    relevance='', incompatible='', reason=''))
    return rows

def key(r):
    return r['configuration'], r['id'], str(r['rank'])

def export(rows, path):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)

def review(rows, path):
    # Resume safely; write after each completed label.
    if not path.exists(): export(rows,path)
    with path.open(encoding='utf-8-sig', newline='') as f:
        saved=list(csv.DictReader(f))
    if len(saved)!=len(rows) or any(key(a)!=key(b) or a['text']!=b['text'] or a['question']!=b['question'] or a['expected_evidence']!=b['expected_evidence'] or a['source']!=b['source'] or str(a['page'])!=str(b['page']) for a,b in zip(saved,rows)):
        raise ValueError('El CSV no corresponde al informe/configuraciones actuales.')
    for r in saved:
        if r['relevance'] != '' and r['incompatible'] != '' and r['reason'].strip(): continue
        print('\n'+'='*72)
        print(r['id'], '|',r['configuration'],'| F'+r['rank'])
        print(r['question']); print('EVIDENCIA ESPERADA:',r['expected_evidence'])
        print('FUENTE:',r['source'],'| PDF p.',r['page']); print('\n'+r['text'])
        print('\n0=irrelevante/incompatible; 1=relacionado pero insuficiente; 2=evidencia directa suficiente para la pregunta.')
        while True:
            val=input('Relevancia (0/1/2, q=salir): ').strip()
            if val=='q': return
            if val in ('0','1','2'): break
        while True:
            inc=input('¿Contiene información clínicamente incompatible con la consulta? (0=no, 1=sí): ').strip()
            if inc in ('0','1') and not (inc=='1' and val!='0'): break
            print('Si es incompatible, la relevancia debe ser 0. Escribe 0 si no es incompatible, o q para salir y revisar.')
            if inc=='q': return
        reason=''
        while not reason: reason=input('Justificación breve: ').strip()
        r.update(relevance=val,incompatible=inc,reason=reason)
        tmp=path.with_suffix('.tmp')
        with tmp.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(saved)
        tmp.replace(path)
    print('Revisión completa.')

def summarize(rows,path):
    with path.open(encoding='utf-8-sig',newline='') as f: saved=list(csv.DictReader(f))
    if len(saved)!=len(rows) or len({key(r) for r in saved})!=len(rows): raise ValueError('Filas faltantes o duplicadas')
    expected={key(r):r for r in rows}
    groups=defaultdict(list)
    for r in saved:
        orig=expected.get(key(r))
        if orig is None or any(str(orig[k])!=r[k] for k in FIELDS[:-3]): raise ValueError('Datos originales modificados en '+str(key(r)))
        if r['relevance'] not in ('0','1','2') or r['incompatible'] not in ('0','1') or not r['reason'].strip() or (r['incompatible']=='1' and r['relevance']!='0'):
            raise ValueError('Etiqueta pendiente o inválida: '+str(key(r)))
        groups[(r['configuration'],r['evaluation_type'],r['id'])].append(r)
    output={}
    for config in sorted({k[0] for k in groups}):
        positives=[v for k,v in groups.items() if k[:2]==(config,'retrieval')]
        negatives=[v for k,v in groups.items() if k[:2]==(config,'future_abstention')]
        def direct(v): return [r for r in v if r['relevance']=='2']
        def rr(v): return max((1/int(r['rank']) for r in direct(v)),default=0)
        flat=[r for v in positives for r in v]
        hits=[r for r in flat if r['page_hit']=='1']
        output[config]={
            'retrieval_queries':len(positives),
            'direct_evidence_hit_rate_at_5':mean(bool(direct(v)) for v in positives),
            'direct_precision_at_5':mean(len(direct(v))/5 for v in positives),
            'direct_mrr_at_5':mean(rr(v) for v in positives),
            'incompatible_chunk_rate':mean(r['incompatible']=='1' for r in flat),
            'queries_with_incompatible_chunk_rate':mean(any(r['incompatible']=='1' for r in v) for v in positives),
            'page_hit_without_direct_evidence_rate':mean(r['relevance']!='2' for r in hits) if hits else None,
            'negative_queries_with_direct_evidence':sum(bool(direct(v)) for v in negatives),
            'negative_query_count':len(negatives),
            'queries_without_direct_evidence':[v[0]['id'] for v in positives if not direct(v)]}
    return output

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['export','review','summarize'])
    parser.add_argument('--input',type=Path,default=Path('data/evaluacion_independiente.json'))
    parser.add_argument('--csv',type=Path,default=Path('data/auditoria_evidencia_AD.csv'))
    parser.add_argument('--configs',nargs='+',choices=['A','B','C','D'],default=['A','D'])
    args=parser.parse_args()
    report=json.loads(args.input.read_text(encoding='utf-8'))
    rows=build_rows(report, list(dict.fromkeys(args.configs)))
    print('SHA256 del informe:',digest(args.input));print('Fragmentos para revisión:',len(rows))
    if args.action=='export': export(rows,args.csv);print('Creado:',args.csv)
    elif args.action=='review': review(rows,args.csv)
    else:
        result=summarize(rows,args.csv)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        out=args.csv.with_suffix('.summary.json')
        out.write_text(json.dumps({'report_sha256':digest(args.input),'labels_sha256':digest(args.csv),'metrics':result},ensure_ascii=False,indent=2),encoding='utf-8')
        print('Creado:',out)

if __name__=='__main__': main()
