"""Read frozen Dental AI artifacts only. No project runtime imports or inference calls."""
from pathlib import Path
import hashlib, json, math, sys, platform, itertools
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evaluation'
E = 'data/experimentos/'
FINAL = E+'documental_e2e_20261206/'
MICRO = E+'structured_outputs_micro_20261206_114543/'
HUMAN = E+'human_reference_20261205/'
SEM = E+'semantic_20261205/'
BED = E+'bedrock_priority_20261205/'
IDS = E+'evidence_ids_20261206/'
BENCH = E+'multimodel_benchmark_20261206_000646_final/'
AI = 'provisional IA; sin revisión humana de salidas'
SYN = 'sintética IA; sin validación clínica'
HUM = 'humana, primer pase de suficiencia; salidas no revisadas'
PREL = 'páginas preliminares; autoría y adjudicación humana no acreditadas'

class Evaluation:
    def __init__(self):
        self.metrics=[]; self.matrices=[]; self.errors=[]; self.inputs={}; self.reports={}; self.paired=[]; self.latencies=[]; self.abstentions=[]; self.rank_cases=[]; self.results=[]
        self.figures=[]; self.inventory=[]
        OUT.mkdir(exist_ok=True); (OUT/'figures').mkdir(exist_ok=True)
    def read(self, rel):
        p=(ROOT/rel).resolve()
        assert p.is_relative_to(ROOT/'data'), p
        assert not any(w in str(p.relative_to(ROOT)).lower() for w in ('holdout','lockbox','protected')), 'Protected input prohibited'
        data=p.read_bytes(); self.inputs[str(p.relative_to(ROOT))]=hashlib.sha256(data).hexdigest()
        return [json.loads(s) for s in data.decode().splitlines() if s.strip()] if p.suffix=='.jsonl' else json.loads(data)
    def add(self, family, dataset, model, metric, n=None, d=None, value=None, reference=AI, unit='caso', limitation='', binomial=False, missing=0, excluded=0, definition=''):
        if value is None and n is not None and d: value=n/d
        lo=hi=None
        if binomial and d and n is not None:
            z=1.959963984540054; p=n/d; a=1+z*z/d; c=(p+z*z/(2*d))/a; h=z*math.sqrt(p*(1-p)/d+z*z/(4*d*d))/a; lo,hi=max(0.0,c-h),min(1.0,c+h)
        self.metrics.append(dict(family=family,dataset=dataset,model=model,metric=metric,value=value,numerator=n,denominator=d,sample_size=d,reference_type=reference,unit=unit,ci95_low=lo,ci95_high=hi,ci_method='Wilson descriptivo; dependencia no corregida' if lo is not None else None,missing=missing,excluded=excluded,limitation=limitation,definition=definition))
    def rate(self,ds,model,name,values,family='generation',reference=AI,limitation='',unit='caso'):
        vs=[v for v in values if v is not None]
        self.add(family,ds,model,name,sum(bool(v) for v in vs),len(vs),reference=reference,unit=unit,missing=len(values)-len(vs),limitation=limitation,binomial=True)
    def classify(self,ds,model,y,p,reference=AI,planned=None):
        """Unknown remains absent from selective confusion; separate action analysis below."""
        assert len(y)==len(p)
        n=len(y); decided=[i for i,v in enumerate(p) if v is not None]
        yy=[bool(y[i]) for i in decided]; pp=[bool(p[i]) for i in decided]
        tn=fp=fn=tp=0
        if decided: tn,fp,fn,tp=map(int,confusion_matrix(yy,pp,labels=[False,True]).ravel())
        self.matrices.append(dict(dataset=ds,model=model,tp=tp,tn=tn,fp=fp,fn=fn,decided=len(decided),unknown=n-len(decided),observed=n,planned=planned or n,not_observed=(planned or n)-n,reference_type=reference))
        self.rate(ds,model,'decision_coverage',[v is not None for v in p],family='classification',reference=reference)
        self.rate(ds,model,'unknown_rate',[v is None for v in p],family='classification',reference=reference)
        specs={'precision':(tp,tp+fp),'recall_sensitivity':(tp,tp+fn),'specificity':(tn,tn+fp),'accuracy':(tp+tn,len(decided)), 'FPR':(fp,fp+tn),'FNR':(fn,fn+tp),'NPV':(tn,tn+fn),'selective_risk':(fp+fn,len(decided)), 'F1':(2*tp,2*tp+fp+fn),'F2':(5*tp,5*tp+4*fn+fp)}
        for name,(a,b) in specs.items(): self.add('classification',ds,model,name,a,b,reference=reference,limitation='Solo decisiones explícitas; unknown excluido y contado por separado. F1/F2: denominador algebraico, no N muestral.',binomial=name not in ('F1','F2'),excluded=n-len(decided))
        ba=((tp/(tp+fn)+tn/(tn+fp))/2) if (tp+fn)*(tn+fp) else None
        den=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
        self.add('classification',ds,model,'balanced_accuracy',d=len(decided),value=ba,reference=reference,limitation='NA si falta una clase real')
        self.add('classification',ds,model,'MCC',d=len(decided),value=(tp*tn-fp*fn)/den if den else None,reference=reference,limitation='NA si denominador degenerado')
        if decided:
            self.reports[ds+' / '+model]=classification_report(yy,pp,labels=[False,True],target_names=['compatible','incompatible'] if 'incompatibilidad' in ds else ['insuficiente','suficiente'],output_dict=True,zero_division=np.nan)
        # Utility of a proposal of sufficient evidence, not actual permission to generate.
        self.add('classification',ds,model,'global_positive_recall_with_unknown_abstention',tp,sum(y),reference=reference,limitation='Unknown cuenta como oportunidad no recuperada; no se convierte en etiqueta negativa',binomial=True)
        return dict(tp=tp,tn=tn,fp=fp,fn=fn)
    def action(self,ds,model,y,p,quality=None,reference=AI):
        assert all(v is not None for v in p)
        tp=sum(a and b for a,b in zip(y,p));fp=sum(not a and b for a,b in zip(y,p));tn=sum(not a and not b for a,b in zip(y,p));fn=sum(a and not b for a,b in zip(y,p)); N=len(y)
        specs={'answer_rate':(tp+fp,N),'abstention_rate':(tn+fn,N),'correct_abstention_rate':(tn,tn+fp),'incorrect_abstention_rate':(fn,tp+fn),'false_answer_rate':(fp,tn+fp),'answerable_question_recall':(tp,tp+fn),'abstention_precision':(tn,tn+fn),'abstention_recall':(tn,tn+fp),'abstention_F1':(2*tn,2*tn+fn+fp)}
        for k,(a,b) in specs.items():self.add('abstention',ds,model,k,a,b,reference=reference,binomial=k!='abstention_F1',limitation='Estado de salida; corrección semántica se mide aparte')
        q=quality or [None]*N
        correct=sum(a and b and v is True for a,b,v in zip(y,p,q)); incorrect=sum(a and b and v is False for a,b,v in zip(y,p,q));unjudged=sum(a and b and v is None for a,b,v in zip(y,p,q))
        for category,count in [('respondible_correcta_segun_criterio',correct),('respondible_incorrecta_segun_criterio',incorrect),('respondible_respuesta_sin_juicio',unjudged),('respondible_abstencion_innecesaria',fn),('no_respondible_bloqueada',tn),('no_respondible_contestada',fp)]:self.abstentions.append(dict(dataset=ds,model=model,category=category,count=count,denominator=N,reference_type=reference))
        # Semantic selective accuracy requires complete judgment coverage of emitted answers.
        if unjudged==0:
            for k,a,b in [('useful_coverage',correct,N),('selective_accuracy',correct,tp+fp),('selective_risk_content',incorrect+fp,tp+fp)]:self.add('abstention',ds,model,k,a,b,reference=reference,binomial=True,limitation='Corrección=contenido completo/fundamentado bajo criterio indicado; no implica contrato')
    def latency(self,ds,model,values,scope,usage=None,costs=None,usable=None):
        vals=[v for v in values if v is not None and np.isfinite(v)]; n=len(vals)
        if not n:return
        row=dict(dataset=ds,model=model,scope=scope,n=n,missing=len(values)-n,mean=np.mean(vals),median=np.median(vals),std=np.std(vals,ddof=1) if n>1 else None,min=min(vals),max=max(vals))
        for q in (50,90,95,99):row['p'+str(q)]=float(np.quantile(vals,q/100,method='inverted_cdf')) if n>1 and (q!=99 or n>=100) else None
        self.latencies.append(row)
        for k,v in row.items():
            if k in ('mean','median','std','min','max','p50','p90','p95','p99'):self.add('performance',ds,model,'latency_'+k,d=n,value=float(v) if v is not None else None,unit='segundos',reference='registro técnico',limitation=scope+'; cuantiles empíricos rango cercano; p99 NA si N<100; no sumar como E2E')
        if usage:
            for key in ('input','output'):
                vs=[u.get(key) for u in usage if u.get(key) is not None]
                self.add('performance',ds,model,key+'_tokens',sum(vs),1,unit='tokens',reference='registro técnico',missing=len(usage)-len(vs));self.metrics[-1]['sample_size']=len(usage)
        if costs is not None:
            cs=[c for c in costs if c is not None]; total=sum(cs)
            self.add('performance',ds,model,'cost_total_reported_usd',total,1,unit='USD',reference='estimación archivada',missing=len(costs)-len(cs),limitation='Uso conocido; faltantes no imputados a cero; no factura');self.metrics[-1]['sample_size']=len(costs)
            self.add('performance',ds,model,'cost_mean_known_request_usd',total,len(cs),unit='USD/consulta con coste conocido',reference='estimación archivada')
            if usable is not None:self.add('performance',ds,model,'cost_per_usable_answer_usd',total,usable,unit='USD/respuesta utilizable',reference=AI,limitation='Todo el coste del brazo dividido por positivos utilizables; NA si ninguno');self.metrics[-1]['sample_size']=len(costs)
    def audit_classification(self):
        x=self.read(SEM+'semantic_comparison.json')
        for name,v in x['methods'].items():
            rs=v['individual']; y=[r['expected']=='suficiente' for r in rs];p=[None if r['prediction']['status'] in ('unknown','clarification') else r['prediction']['status']=='sufficient' for r in rs]
            self.classify('challenge150_suficiencia',name,y,p)
            if name=='C_local_judge':self.latency('challenge150_suficiencia',name,[r['latency_ms']/1000 for r in rs],'juicio local Qwen; concurrencia histórica')
            for r,a,b in zip(rs,y,p):
                if b is not None and a!=b:self.errors.append(dict(dataset='challenge150_suficiencia',model=name,case_id=r['id'],stage='suficiencia',error='false_sufficient' if b else 'false_insufficient',authority=AI))
        x=self.read(HUMAN+'sufficiency_evaluation.json')
        for name,v in x['methods'].items():
            rs=[r for r in v['cases'] if r['reference_binary_eligible']]; self.classify('human13_suficiencia',name,[r['expected_sufficient'] for r in rs],[None if r['prediction']['status']=='unknown' else r['prediction']['status']=='sufficient' for r in rs],HUM,planned=13)
        for name,v in x['methods'].items():self.add('classification','human13_suficiencia',name,'prediction_availability',len(v['cases']),13,reference=HUM,binomial=True,missing=13-len(v['cases']),limitation='Disponibilidad archivada, distinta de cobertura entre predicciones observadas')
        rs=self.read(BED+'P0_sufficiency_results.jsonl')
        for origin in ['all_preregistered']+sorted(set(r['origin'] for r in rs)):
            sub=[r for r in rs if origin=='all_preregistered' or r['origin']==origin]
            for name,key in [('Nova2','prediction'),('conservador','baseline_conservative'),('componentes','baseline_components')]:
                self.classify('P0_24/'+origin,name,[r['expected_sufficient_ai'] for r in sub],[None if r[key]['status']=='unknown' else r[key]['status']=='sufficient' for r in sub],reference='mixta preregistrada: reglas sintéticas y extractos documentales IA' if origin=='all_preregistered' else (AI if 'publisher' in origin else SYN))
        self.latency('P0_24','Nova2',[r['latency_seconds'] for r in rs],'inferencia remota archivada')
        ch=self.read('data/evaluacion_challenge.json')
        for name,v in ch['validators'].items():
            for dim in ['clinical','source']:
                c=v['aggregate'][dim];tp,tn,fp,fn=[c[k] for k in ('tp','tn','fp','fn')]
                # Frozen aggregate pertains to detecting INCOMPATIBILITY; explicitly distinct from sufficiency.
                self.classify('challenge150_deteccion_incompatibilidad_'+dim,name,[True]*tp+[False]*tn+[False]*fp+[True]*fn,[True]*tp+[False]*tn+[True]*fp+[False]*fn)
                self.matrices[-1]['observed']=150;self.matrices[-1]['not_labeled']=150-c['n'];self.matrices[-1]['positive_class']='incompatibilidad, no suficiencia'
                for metric in self.metrics:
                    if metric['dataset']=='challenge150_deteccion_incompatibilidad_'+dim and metric['model']==name:
                        metric['excluded']=150-c['n'];metric['limitation']+=' Positivo=incompatibilidad; casos sin etiqueta determinada excluidos; no es suficiencia.'
        guard=self.read('data/evaluacion_offline_guard.json')
        self.inventory.append(dict(artifact='data/evaluacion_offline_guard.json',scope='guarda operativa: unknown no autoriza generación',keys=list(guard)))
    def multiclass(self,ds,model,y,p,reference=AI):
        labels=sorted(set(y)|set(p)); report=classification_report(y,p,labels=labels,output_dict=True,zero_division=np.nan); self.reports[ds+'/'+model]=report
        for avg in ('macro','micro','weighted'):
            pr,re,f1,_=precision_recall_fscore_support(y,p,average=avg,zero_division=np.nan)
            for k,v in [('precision',pr),('recall',re),('F1',f1)]:self.add('multiclass',ds,model,k+'_'+avg,d=len(y),value=float(v),reference=reference,limitation='Clases explícitas; no suficiencia clínica')
        self.rate(ds,model,'accuracy',[a==b for a,b in zip(y,p)],family='multiclass',reference=reference)
    def multilabel_topics(self,ds,model,rs,refkey,predkey):
        from sklearn.preprocessing import MultiLabelBinarizer
        y=[([r[refkey]['topic']] if r[refkey]['topic'] else ['__ninguno__']) for r in rs]
        p=[r[predkey]['topics'] or ['__ninguno__'] for r in rs]
        mlb=MultiLabelBinarizer().fit(y+p);yy=mlb.transform(y);pp=mlb.transform(p)
        self.reports[ds+'/'+model]=classification_report(yy,pp,target_names=mlb.classes_,output_dict=True,zero_division=np.nan)
        for avg in ('macro','micro','weighted'):
            pr,re,f1,_=precision_recall_fscore_support(yy,pp,average=avg,zero_division=np.nan)
            for k,v in [('precision',pr),('recall',re),('F1',f1)]:self.add('multiclass',ds,model,k+'_'+avg,d=len(rs),value=float(v),reference=AI,limitation='Multietiqueta por tema; __ninguno__ es estado explícito. No elegir un tema arbitrario ni fusionar etiquetas.')
    def queries_and_nli(self):
        q=self.read(SEM+'query_understanding.json')['new_examples'];llm=self.read(SEM+'query_understanding_llm.json')['results'];merge=self.read(SEM+'query_merged_analysis.json')['individual'];nova=self.read(BED+'P1_query_results.jsonl')
        self.query_flags={}
        # Preserve historical membership agreement and additionally show strict set agreement.
        for model,rs,refkey,predkey in [('baseline',q,'expected_ai_provisional','baseline'),('NLI',q,'expected_ai_provisional','semantic'),('Qwen',llm[:24],'expected','prediction'),('Nova2',[r for r in nova if r['id'].startswith('N')],'expected','prediction')]:
            flags=[(r[refkey]['topic'] in r[predkey]['topics']) if r[refkey]['topic'] else not r[predkey]['topics'] for r in rs];self.query_flags[model]=dict(zip([r['id'] for r in rs],flags));self.rate('query_new24',model,'topic_agreement_historical',flags,family='query')
            y=[r[refkey]['topic'] or '__ninguno__' for r in rs];p=['+'.join(sorted(r[predkey]['topics'])) or '__ninguno__' for r in rs];self.multilabel_topics('query_multilabel24',model,rs,refkey,predkey)
            self.rate('query_new24',model,'topic_exact_set_agreement',[set(r[predkey]['topics'])==({r[refkey]['topic']} if r[refkey]['topic'] else set()) for r in rs],family='query')
        self.rate('query_new24','baseline_Qwen_merge','topic_agreement_historical',[r['agreement'] for r in merge],family='query')
        self.query_flags['merge']={r['id']:r['agreement'] for r in merge}
        nli=self.read(SEM+'nli_citations.json')['cases'];self.multiclass('nli_synthetic20','NLI',[r['expected_relation'] for r in nli],[r['predicted_relation'] for r in nli],SYN)
        # Appropriate continuous scores exist here, only for synthetic entailment/contradiction classifier.
        self.nli=nli
        for label in ('entailment','contradiction'):
            y=[r['expected_relation']==label for r in nli];s=[r['scores'][label] for r in nli]
            self.add('multiclass','nli_synthetic20','NLI','ROC_AUC_'+label,d=len(y),value=roc_auc_score(y,s),reference=SYN,limitation='One-vs-rest, puntuación NLI continua no calibrada')
            self.add('multiclass','nli_synthetic20','NLI','average_precision_'+label,d=len(y),value=average_precision_score(y,s),reference=SYN,limitation='AP escalonada como resumen PR; no probabilidad calibrada')
    def rank_metrics(self,ds,model,records,ks,reference,level):
        """records: (id, ranked IDs, relevant ID set), one credit per distinct annotated unit."""
        for k in ks:
            vals={m:[] for m in ['precision','recall','hit_rate','MRR','MAP','nDCG']}
            for case,ranked,refs in records:
                seen=set();rel=[]
                for item in ranked[:k]: rel.append(int(item in refs and item not in seen));seen.add(item)
                hits=sum(rel);rr=next((1/(j+1) for j,a in enumerate(rel) if a),0);ap=sum(sum(rel[:j+1])/(j+1) for j,a in enumerate(rel) if a)/len(refs)
                idcg=sum(1/math.log2(j+2) for j in range(min(k,len(refs))));ndcg=sum(a/math.log2(j+2) for j,a in enumerate(rel))/idcg
                for m,v in [('precision',hits/k),('recall',hits/len(refs)),('hit_rate',int(hits>0)),('MRR',rr),('MAP',ap),('nDCG',ndcg)]:vals[m].append(v)
                self.rank_cases.append(dict(dataset=ds,model=model,case_id=case,k=k,relevant_hits=hits,reference_count=len(refs),precision=hits/k,recall=hits/len(refs),hit_rate=int(hits>0),MRR=rr,MAP=ap,nDCG=ndcg,level=level))
            for m,vs in vals.items():self.add('retrieval',ds,model,m+'@'+str(k),sum(vs),len(vs),reference=reference,unit=level+'; media por consulta',binomial=m=='hit_rate',definition='Suma de valores por consulta / N consultas; MAP@K usa total de referencias anotadas por consulta',limitation='Relevancia binaria. No anotado=sin crédito, no juicio de irrelevancia; duplicados sin crédito adicional; P@K divide por K aun si faltan resultados. Referencias no exhaustivas.')
    def retrieval(self):
        x=self.read('data/evaluacion_independiente_enriched.json')
        self.independent=x['configurations']
        self.inventory.append(dict(artifact='data/evaluacion_independiente_enriched.json',total_cases=30,retrieval_cases=22,controls_not_in_ranking=6,future_abstention_excluded=2))
        for model,v in self.independent.items():
            rs=[r for r in v['results'] if r['evaluation_type']=='retrieval']; rec=[(r['id'],[(p['source'],p['page']) for p in r['passages']],{(p['source'],p['page']) for p in r['relevant_pages']}) for r in rs]
            self.rank_metrics('independent22_pages',model,rec,[1,3,5],PREL,'página anotada en posiciones de chunks')
            for m in ('precision','recall','hit_rate','nDCG','MAP','MRR'):self.add('retrieval','independent22_pages',model,m+'@10',reference=PREL,limitation='NA: solo cinco posiciones archivadas; no se rellena el ranking truncado')
            for met,vals in [('zero_result_rate',[not r['passages'] for r in rs]),('document_coverage',[len({p['source'] for p in r['passages']}&{p['source'] for p in r['relevant_pages']})/len({p['source'] for p in r['relevant_pages']}) for r in rs]),('document_diversity',[len({p['source'] for p in r['passages']}) for r in rs]),('page_redundancy',[1-len({(p['source'],p['page']) for p in r['passages']})/len(r['passages']) if r['passages'] else 0 for r in rs])]:
                self.add('retrieval','independent22_pages',model,met,sum(vals),len(vals),reference=PREL,limitation='Redundancia por página, no similitud semántica de fragmentos')
            self.latency('independent22_pages',model,[r['latency_seconds'] for r in rs],'recuperación local histórica completa, incluye clasificación')
            for metric,arch in [('precision','precision_page_at_5'),('recall','recall_page_at_5'),('hit_rate','hit_rate_at_5'),('MRR','reciprocal_rank'),('nDCG','ndcg_page_at_5')]:
                calculated=next(m['value'] for m in self.metrics if m['dataset']=='independent22_pages' and m['model']==model and m['metric']==metric+'@5');assert math.isclose(calculated,v['summary'][arch],abs_tol=1e-10)
        contexts=self.read(FINAL+'frozen_contexts.json')['cases'];dataset=self.read(FINAL+'dataset.json')['cases'];self.contexts={c['id']:c for c in contexts};self.dataset={r['id']:r for r in dataset}
        archived=self.read(FINAL+'retrieval_metrics.json');self.archived_retrieval=archived
        for model in ['FTS5','embedding','RRF_archived_candidates','hybrid_score_diagnostic','reranking']:
            records=[]
            for d in dataset:
                if d['oracle_expected_status']!='answer':continue
                ranked=self.contexts[d['id']]['retrieval']['ranked'];vr=sorted([p for p in ranked if p['vector_rank'] is not None],key=lambda p:p['vector_rank']);lr=sorted([p for p in ranked if p['lexical_rank'] is not None],key=lambda p:p['lexical_rank'])
                assert [p['vector_rank'] for p in vr]==list(range(1,len(vr)+1));assert [p['lexical_rank'] for p in lr]==list(range(1,len(lr)+1));assert len(vr)==20
                if model=='FTS5':chosen=lr
                elif model=='embedding':chosen=vr
                elif model.startswith('RRF'):
                    # Stable original candidate insertion: vector first then lexical; reciprocal_rank_fusion k=60.
                    union=list({p['segment_id']:p for p in vr+lr}.values());chosen=sorted(union,key=lambda p:sum(1/(60+p[key]) for key in ['vector_rank','lexical_rank'] if p[key] is not None),reverse=True)
                elif model=='hybrid_score_diagnostic':chosen=sorted(ranked,key=lambda p:p['score']+0.1*sum(1/(60+p[key]) for key in ['vector_rank','lexical_rank'] if p[key] is not None)/(2/61),reverse=True)
                else:chosen=ranked
                records.append((d['id'],[p['segment_id'] for p in chosen],set(d['reference_segment_ids'])))
            self.rank_metrics('final_original8_segments',model,records,[1,3,5,10],AI,'segmento')
        # Selected-context source/condition coverage are frozen diagnostics, not semantic generation labels.
        original=[d for d in dataset if d['oracle_expected_status']=='answer']
        self.rate('final_original8_segments','selected_context','requested_source_match',[r['selected_source_matches_requested'] for r in archived['cases'] if r['id'] in {d['id'] for d in original}],family='retrieval',reference=AI,limitation='Restricción de fuente, no cobertura exhaustiva de condiciones')
        # Freeze cross-checks from query records, not just report prose.
        positives=[r for r in archived['cases'] if self.dataset[r['id']]['oracle_expected_status']=='answer']
        assert len(positives)==8
        assert sum(r['rank_metrics']['3']['hit'] for r in positives)==8
        assert sum(r['reciprocal_rank'] for r in positives)==7.5
        for metric,key in [('selected_segment_recall','selected_context_segment_recall'),('component_availability','component_availability')]:
            if key=='selected_context_segment_recall':n=sum(r[key]['n'] for r in positives);d=sum(r[key]['d'] for r in positives)
            else:n=sum(r[key]['n'] for r in positives);d=sum(r[key]['d'] for r in positives)
            self.add('retrieval','final_original8_segments','selected_context',metric,n,d,reference=AI,binomial=True,unit='segmento' if metric.startswith('selected') else 'componente',limitation='Anclas exactas en contexto, no calidad de salida; unidades dentro de preguntas dependientes')
        self.latency('final12_contexts','hybrid_rerank',[c['retrieval']['latency_seconds'] for c in contexts],'recuperación local congelada; independiente del tiempo de inferencia remota')
        self.inventory.append(dict(scope='Retrieval histórico',artifact='data/experimentos_retrieval.json',note='E2_lexical es expansión léxica sobre híbrido, no FTS5 puro'))
        # Audit additional historical configurations without recomputing retrieval or merging datasets.
        self.historical_retrieval=[]
        for f in ['data/experimentos_retrieval.json','data/experimentos_diversidad.json','data/evaluacion_v1_v2.json','data/evaluacion_independiente_baseline.json']:
            h=self.read(f);self.historical_retrieval.append((f,h));self.inventory.append(dict(artifact=f,scope='ranking histórico preservado; dataset propio',configurations=list(h.get('configurations',h.get('summaries',h)).keys())))
    def historical_summaries(self):
        for file,h in self.historical_retrieval:
            if file.endswith('evaluacion_independiente_baseline.json'):
                cfg=h['configurations'];ds='independent22_baseline_snapshot'
            elif 'summaries' in h:
                cfg={k:dict(summary=v,results=h['results'][k]) for k,v in h['summaries'].items()};ds='legacy7_index_versions'
            else:cfg=h;ds='legacy7_'+Path(file).stem
            for model,v in cfg.items():
                rs=[r for r in v['results'] if r.get('metrics') is not None];n=len(rs)
                for key in ['precision_page_at_5','recall_page_at_5','hit_rate_at_5','reciprocal_rank','ndcg_page_at_5']:
                    values=[r['metrics'][key] for r in rs];assert math.isclose(sum(values)/n,v['summary'][key],abs_tol=1e-10)
                    self.add('retrieval',ds,model,key,sum(values),n,reference='referencia documental preliminar; revisión humana no acreditada',unit='página anotada en posiciones de chunks',binomial=key=='hit_rate_at_5',limitation='Mismo conjunto solo dentro de este dataset; no repetir ni mezclar snapshots')
                self.latency(ds,model,[r['latency_seconds'] for r in rs],'recuperación local histórica')
    def generation(self):
        self.final_inspection=self.read(FINAL+'assistant_local_inspection.json')['cases'];ins={r['job_id']:r for r in self.final_inspection};ref={r['id']:r for r in self.read(FINAL+'context_references.json')['cases']}
        summary=self.read(FINAL+'tramo2_results_summary.json');self.final_summary=summary
        self.final_raw={}
        for p in sorted((ROOT/FINAL/'results').glob('*.json')):
            r=self.read(str(p.relative_to(ROOT)));self.final_raw[r['job_id']]=r
        assert len(self.final_raw)==24
        for cond in ['oracle','retrieved']:
            rs=[r for k,r in sorted(self.final_raw.items()) if k.startswith(cond+':')]; ds='final12_'+cond;model='Haiku4.5_native_JSON'; judgments=[ins[r['job_id']] for r in rs]
            y=[ref[r['job_id'].split(':')[1]][cond+'_expected_status']=='answer' for r in rs];p=[r['deterministic']['logical_result']['status']=='answer' for r in rs]
            self.classify(ds,model,y,p);self.action(ds,model,y,p,[j['positive_complete_grounded_content_local'] for j in judgments])
            for name,key in [('schema_compliance','transport_schema_valid'),('contract_compliance','contract_compliant')]:self.rate(ds,model,name,[r['deterministic'][key] for r in rs],reference='validación técnica determinista')
            self.rate(ds,model,'JSON_validity',[r['deterministic']['text_parse']['strict_original_object_valid'] for r in rs],reference='validación técnica determinista')
            self.rate(ds,model,'response_availability',[r['record']['event']=='completed' for r in rs],reference='registro técnico')
            self.rate(ds,model,'provider_error_rate',[r['record']['event']!='completed' for r in rs],reference='registro técnico')
            pos=[j for j,a in zip(judgments,y) if a]
            for metric,key in [('answer_complete_grounded','positive_complete_grounded_content_local'),('usable_positive_rate','usable_documental_answer_under_frozen_criteria'),('content_supported_answer_rate','content_supported_by_context_local')]:self.rate(ds,model,metric,[j[key] for j in pos],limitation='Juicio por respuesta/contexto; no tasa de afirmaciones ni revisión humana')
            self.rate(ds,model,'original8_complete_grounded',[j['positive_complete_grounded_content_local'] for j in judgments if self.dataset[j['job_id'].split(':')[1]]['oracle_expected_status']=='answer'])
            self.rate(ds,model,'usable_answer_rate_all_queries',[j['usable_documental_answer_under_frozen_criteria'] for j in judgments])
            # End-to-end includes an adequate abstention, but labels are exploratory IA, not clinical release.
            self.rate(ds,model,'end_to_end_success_documentary',[j['usable_documental_answer_under_frozen_criteria'] if a else (j['semantic_abstention_adequate_local'] and j['official_contract_valid']) for j,a in zip(judgments,y)],limitation='Éxito=positivo utilizable o abstención con motivo y contrato; no aprobación clínica')
            self.rate(ds,model,'grounded_answer_rate',[j['content_supported_by_context_local'] for j,b in zip(judgments,p) if b],limitation='Juicio por respuesta emitida; no entailment exhaustivo por afirmación/cita')
            self.rate(ds,model,'abstention_reason_fidelity',[j['semantic_abstention_adequate_local'] for j,a in zip(judgments,y) if not a])
            self.rate(ds,model,'component_completeness',[c['fully_expressed_in_logical_output'] for j,a in zip(judgments,y) if a for c in j['components']],unit='componente',limitation='Componentes dependientes dentro de cada respuesta')
            actual={'native_schema_valid':sum(r['deterministic']['transport_schema_valid'] for r in rs),'contract_valid':sum(r['deterministic']['contract_compliant'] for r in rs),'positive_complete_grounded_content_local':sum(j['positive_complete_grounded_content_local'] for j in pos),'usable_positive_with_contract_and_content':sum(j['usable_documental_answer_under_frozen_criteria'] for j in pos)}
            for k,v in actual.items():assert v==summary['by_condition'][cond][k]['n'],(cond,k)
            costs=[r['record'].get('estimated_cost_usd') for r in rs];usage=[dict(input=r['record']['usage'].get('inputTokens'),output=r['record']['usage'].get('outputTokens')) for r in rs]
            assert math.isclose(sum(costs),summary['by_condition'][cond]['estimated_usage_cost_usd'],abs_tol=1e-10)
            self.latency(ds,model,[r['record']['latency_seconds'] for r in rs],'inferencia remota cliente; no latencia completa de consulta',usage,costs,actual['usable_positive_with_contract_and_content'])
            for r,j in zip(rs,judgments):
                case=r['job_id'].split(':')[1]
                for stage,failed,label in [('resolucion_citas',not r['deterministic']['contract_compliant'],'contrato_fallido'),('completitud',j['expected_status']=='answer' and not j['required_content_complete_local'],'contenido_incompleto'),('suficiencia',j['unexpected_abstention'],'abstencion_con_evidencia'),('motivo_abstencion',j['unsupported_statement_in_reason'],'afirmacion_no_respaldada_en_motivo')]:
                    if failed:self.errors.append(dict(dataset=ds,model=model,case_id=case,stage=stage,error=label,authority=AI if stage!='resolucion_citas' else 'determinista'))
        # Citation-level technical precision is distinct from semantic citation precision.
        cites=self.read(FINAL+'citation_diagnostics.json')['citations'];self.citations=cites
        for cond in ['oracle','retrieved']:
            cs=[c for c in cites if c['job_id'].startswith(cond+':')]
            for name,key in [('citation_resolvable_rate','registered_ref'),('citation_exact_resolvable_rate','literal_quote_corresponds_to_registered_ref'),('quote_occurs_anywhere_diagnostic','diagnostic_quote_occurs_somewhere_in_supplied_context')]:self.rate('final12_'+cond,'Haiku4.5_native_JSON',name,[bool(c[key]) for c in cs],unit='cita en respuesta emitida',reference='validación técnica determinista',limitation='No prueba pertinencia o respaldo semántico; citas entre sí dependientes')
            rs=[r for k,r in self.final_raw.items() if k.startswith(cond+':') and r['deterministic']['logical_result']['status']=='answer']
            claims=[c for r in rs for c in r['deterministic']['logical_result']['claims']]
            self.rate('final12_'+cond,'Haiku4.5_native_JSON','claims_with_citation',[bool(c.get('evidence')) for c in claims],unit='afirmación',reference='validación técnica determinista')
            exact={(c['job_id'],c['claim_id']) for c in cs if c['literal_quote_corresponds_to_registered_ref']}
            flags=[(r['job_id'],c['id']) in exact for r in rs for c in r['deterministic']['logical_result']['claims']]
            self.rate('final12_'+cond,'Haiku4.5_native_JSON','claims_with_exact_resolvable_citation',flags,unit='afirmación',reference='validación técnica determinista')
        assert len(cites)==44 and sum(c['literal_quote_corresponds_to_registered_ref'] for c in cites)==12
        assert sum(bool(c['diagnostic_quote_occurs_somewhere_in_supplied_context']) for c in cites)==35
        # Microbenchmark: compare arms only within these same six fictional cases.
        micro_ds={r['id']:r for r in self.read(MICRO+'micro_dataset.json')['cases']};mi=self.read(MICRO+'assistant_local_inspection.json')['cases'];self.micro_inspection=mi;ms=self.read(MICRO+'micro_results_summary.json');self.micro_summary=ms
        mraw=[self.read(str(p.relative_to(ROOT))) for p in sorted((ROOT/MICRO/'results').glob('*.json'))];self.micro_raw=mraw
        for arm in sorted(ms['arms']):
            rs=[r for r in mraw if r['job']['arm']==arm];js={j['case_id']:j for j in mi if j['arm']==arm};ds='micro6_fictional';y=[micro_ds[r['job']['case_id']]['expected_status']=='answer' for r in rs];p=[r['decoded']['logical_result']['status']=='answer' for r in rs]
            self.classify(ds,arm,y,p,SYN);self.action(ds,arm,y,p,[js[r['job']['case_id']]['positive_meets_local_criteria'] for r in rs],SYN)
            for name,key in [('schema_compliance','transport_schema_valid'),('contract_compliance','contract_compliant')]:self.rate(ds,arm,name,[r['decoded'][key] for r in rs],reference='determinista; reglas ficticias')
            if arm=='haiku45_native_json':self.rate(ds,arm,'JSON_validity',[r['decoded']['text_parse']['strict_original_object_valid'] for r in rs],reference='JSON original estricto; sin reparación')
            else:self.add('generation',ds,arm,'JSON_validity',reference='canal Tool Use',limitation='NA para texto JSON: salida nativa de argumentos Tool Use; esquema/contrato se evalúan en su canal previsto')
            self.rate(ds,arm,'response_availability',[r['record']['event']=='completed' for r in rs],reference='registro técnico')
            self.rate(ds,arm,'provider_error_rate',[r['record']['event']!='completed' for r in rs],reference='registro técnico')
            self.rate(ds,arm,'positive_complete_grounded',[js[r['job']['case_id']]['positive_meets_local_criteria'] for r,a in zip(rs,y) if a],reference=SYN)
            self.rate(ds,arm,'answer_citation_correspondence',[js[r['job']['case_id']]['all_citations_correspond_deterministically'] for r,b in zip(rs,p) if b],reference='determinista; no respaldo semántico')
            self.latency(ds,arm,[r['record']['latency_seconds'] for r in rs],'inferencia remota cliente; N=6',costs=[r['record'].get('estimated_cost_usd') for r in rs],usage=[dict(input=r['record']['usage']['inputTokens'],output=r['record']['usage']['outputTokens']) for r in rs],usable=sum(js[r['job']['case_id']]['positive_meets_local_criteria'] is True for r in rs))
        for j in mi:
            if j['positive_meets_local_criteria'] is False or j['negative_abstention_correct'] is False:self.errors.append(dict(dataset='micro6_fictional',model=j['arm'],case_id=j['case_id'],stage='semantica',error='positivo_incompleto' if j['positive_meets_local_criteria'] is False else 'fuente_incorrecta_en_negativo',authority=SYN))
        # Qwen: raw schema and alignment/contract stages must not be conflated.
        la=self.read(HUMAN+'local_generation_analysis.json');lr=self.read(HUMAN+'local_generation_results.json')['cases'];ds='human13_local_generation';model='Qwen3:1.7B'
        self.classify(ds,model,[r['human_expected_status']=='answer' for r in la['cases']],[r['predicted_status']=='answer' for r in la['cases']],HUM)
        self.action(ds,model,[r['human_expected_status']=='answer' for r in la['cases']],[r['predicted_status']=='answer' for r in la['cases']],reference=HUM)
        self.rate(ds,model,'response_availability',[r['response_received'] for r in la['cases']],reference='registro técnico local')
        self.rate(ds,model,'provider_error_rate',[not r['response_received'] for r in la['cases']],reference='registro técnico local')
        self.rate(ds,model,'JSON_validity',[isinstance(r['raw_model_payload'],dict) for r in lr],reference='JSON crudo archivado antes de alineación; sin reparar')
        for metric,key in [('schema_compliance','raw_schema_valid'),('citation_alignment_rate','citation_alignment_succeeded'),('contract_compliance','contract_valid')]:self.rate(ds,model,metric,[r[key] for r in la['cases']],reference='determinista; contexto con etiqueta humana')
        for r in la['cases']:
            if not r['contract_valid']:self.errors.append(dict(dataset=ds,model=model,case_id=r['id'],stage='contrato',error='; '.join(r['errors']),authority='determinista'))
        self.latency(ds,model,[r['latency_seconds'] for r in lr],'inferencia local completa Ollama',usage=[dict(input=r['usage'].get('prompt_eval_count'),output=r['usage'].get('eval_count')) for r in lr])
        self.add('performance',ds,model,'additional_AWS_cost_usd',0,1,unit='USD',reference='registro técnico',limitation='No mide coste eléctrico/hardware de inferencia local')
        # P2: recompute semantic dimensions from existing judgments; preserve missing human judgments.
        for variant in ['P2_generation','P2_generation_neutral']:
            rs=self.read(BED+variant+'_results.jsonl');js=self.read(BED+variant+'_semantic_judgments_AI.json');frozen=self.read(BED+variant+'_metrics.json');ds=variant+'_6';model='Nova2_Lite'
            self.classify(ds,model,[r['expected_status_ai']=='answer' for r in rs],[r['prediction']['status']=='answer' for r in rs])
            self.rate(ds,model,'contract_compliance',[r['audit']['structurally_valid'] for r in rs],reference='validación técnica determinista')
            groups={'claim_faithfulness':[],'answer_relevance':[],'unsupported_claim_rate':[],'contradiction_rate':[],'citation_semantic_precision':[],'citation_semantic_recall_emitted_claims':[],'translation_fidelity':[],'answer_completeness':[],'negation_preservation':[],'condition_preservation':[]}
            for j in js:
                for c in j.get('claims',{}).values():
                    groups['claim_faithfulness'].append(c['relation']=='supported' if c.get('relation') is not None else None);groups['unsupported_claim_rate'].append(c['relation']=='unsupported' if c.get('relation') is not None else None);groups['contradiction_rate'].append(c['relation']=='contradicted' if c.get('relation') is not None else None);groups['answer_relevance'].append(c.get('relevant'));groups['citation_semantic_recall_emitted_claims'].append(c.get('supported_by_citations'));groups['translation_fidelity'].append(c.get('translation_faithful'));groups['citation_semantic_precision'].extend(c.get('citation_links',{}).values())
                groups['answer_completeness'].extend(j.get('reference_facts_covered',{}).values());groups['negation_preservation'].extend(j.get('preserve_negations',{}).values());groups['condition_preservation'].extend(j.get('preserve_conditions_and_exceptions',{}).values())
            for name,vs in groups.items():self.rate(ds,model,name,vs,unit='hecho de referencia' if name=='answer_completeness' else 'condición/negación' if 'preservation' in name else 'cita' if name=='citation_semantic_precision' else 'afirmación',limitation='Juicios IA archivados, subconjunto documental de tres positivos; no medida clínica general')
            for group,v in frozen['semantic'].items():
                if group=='human':
                    for metric,vv in v.items():self.add('generation',ds,model,'human_'+metric,reference='humana pendiente',limitation='NA: no revisión humana de salida',missing=vv.get('eligible',0))
            self.latency(ds,model,[r['latency_seconds'] for r in rs],'inferencia remota archivada')
        self.inventory.append(dict(artifact=HUMAN+'generation_structure_evaluation.json',scope='Nova archivado enlazado exactamente a solo 3/13 contextos humanos; no negativos; 2/3 contratos en cada variante',data=self.read(HUMAN+'generation_structure_evaluation.json')['variants'].keys().__str__()))
        for phase in ['P3_claims','P3_claims_documental']:
            pairs=self.read(BED+phase+'_results.jsonl')
            self.multiclass(phase+'_relations','Nova2_Lite',[r['expected_relation_ai'] for r in pairs],[r['prediction']['relation'] for r in pairs],SYN if phase=='P3_claims' else AI)
            self.latency(phase+'_relations','Nova2_Lite',[r['latency_seconds'] for r in pairs],'juicio remoto de relaciones archivado')
        # Old prompt-only benchmark keeps provider errors and strict-original parsing failures.
        br=[self.read(str(p.relative_to(ROOT))) for p in sorted((ROOT/BENCH/'results').glob('*.json'))]
        for model in sorted({r['job']['model'] for r in br}):
            rs=[r for r in br if r['job']['model']==model];completed=[r for r in rs if r['record']['event']=='completed'];ds='multimodel_prompt_partial';name=model+'_prompt'
            self.rate(ds,name,'response_availability',[r['record']['event']=='completed' for r in rs],reference='registro técnico')
            self.rate(ds,name,'provider_error_rate',[r['record']['event']!='completed' for r in rs],reference='registro técnico')
            self.rate(ds,name,'JSON_validity',[r.get('evaluation',{}).get('json_valid') for r in completed],reference='validación estricta original; no reparación',limitation='Muestra interrumpida; no comparar con microbenchmark como mejora causal')
            self.rate(ds,name,'schema_compliance',[r.get('evaluation',{}).get('schema_valid') for r in completed],reference='validación estricta original')
            self.latency(ds,name,[r['record'].get('latency_seconds') for r in completed],'inferencia remota completada; fallos excluidos de distribución de latencia',usage=[dict(input=r['record'].get('usage',{}).get('inputTokens'),output=r['record'].get('usage',{}).get('outputTokens')) for r in rs],costs=[r['record'].get('estimated_cost_usd') for r in rs])
        # Constrained IDs: raw parse diagnostic only, never repaired/resolved projection.
        ids=self.read(IDS+'results_summary.json');raw=self.read(IDS+'results/I01.json');j=self.read(IDS+'assistant_local_inspection.json');self.ids_summary=ids
        for metric,n,d in [('response_availability',1,1),('schema_compliance',int(raw['decoded']['structural_valid']),1),('contract_compliance',int(raw['decoded']['documental_contract_valid']),1),('known_id_occurrences',ids['id_selection_raw_diagnostic']['known_in_request'],ids['id_selection_raw_diagnostic']['occurrences']),('fully_supported_claim_rate',sum(c['relation_to_selected_text']=='supported' for c in j['claims']),len(j['claims'])),('partially_supported_claim_rate',sum(c['relation_to_selected_text']=='partially_supported' for c in j['claims']),len(j['claims']))]:self.add('generation','constrained_ids1_of6','Haiku4.5_native_JSON',metric,n,d,reference=AI if 'claim' in metric else 'validación técnica',binomial=True,limitation='Un caso observado, cinco sin ejecutar por STOP; proyección backend rechazada; IDs crudos sin reparación')
        self.errors.append(dict(dataset='constrained_ids1_of6',model='Haiku4.5_native_JSON',case_id='I01',stage='contrato_ID',error=raw['decoded']['error'],authority='determinista'))
        self.add('abstention','constrained_ids1_of6','Haiku4.5_native_JSON','correct_abstention_rate',d=0,reference=AI,missing=2,limitation='NA: los dos negativos previstos no se ejecutaron')
        self.latency('constrained_ids1_of6','Haiku4.5_native_JSON',[raw['record']['latency_seconds']],'inferencia remota única; sin percentiles',usage=[dict(input=raw['record']['usage']['inputTokens'],output=raw['record']['usage']['outputTokens'])],costs=[raw['record']['estimated_cost_usd']],usable=0)
        # Earliest synthetic pilot: availability separate from received-status concordance.
        pilot=self.read(E+'grounded_answers_20261205/generator_pilot/aggregate_analysis.json');ps=pilot['summary'];self.pilot_summary=ps
        for metric,n,d in [('response_availability',ps['provider_responses'],ps['attempts']),('provider_error_rate',ps['provider_errors'],ps['attempts']),('contract_compliance',ps['structured_valid'],ps['provider_responses']),('state_agreement_received',ps['reference_status_agreement_completed'],ps['provider_responses'])]:self.add('generation','synthetic_pilot12','Nova2_Lite',metric,n,d,reference=SYN,binomial=True,limitation='Fallo inicial sin uso conocido; estados entre respuestas recibidas')
        self.latency('synthetic_pilot12','Nova2_Lite',[r['latency_seconds'] for r in pilot['cases'] if not r.get('error')],'inferencia remota entre respuestas recibidas')
        phases=self.read(BED+'phase_usage.json')
        for phase,b in phases.items():
            for met,key,unit in [('cost_total_reported_usd','estimated_usd','USD'),('input_tokens','input_tokens','tokens'),('output_tokens','output_tokens','tokens')]:self.add('performance',phase+'_phase','Nova2_Lite',met,b[key],1,reference='registro técnico estimado',unit=unit,limitation='Resumen no acumulativo de fase; no sumar otra vez con sus subtablas');self.metrics[-1]['sample_size']=b['n']
            self.add('performance',phase+'_phase','Nova2_Lite','cost_mean_known_request_usd',b['estimated_usd'],b['n'],reference='registro técnico estimado',unit='USD/consulta')
        self.latency('query70','Nova2_Lite',[r['latency_seconds'] for r in self.read(BED+'P1_query_results.jsonl')],'extracción de consulta remota archivada; 24 nuevos y 46 históricos')
        # Final cumulative snapshot: report once, never sum cumulative snapshots.
        verification=self.read(IDS+'execution_verification_final.json');self.inventory.append(dict(artifact=IDS+'execution_verification_final.json',scope='cierre final e integridad histórica',keys=list(verification)))
        # Cumulative total is frozen in the final execution snapshot; locate only budget-shaped dicts.
        def budgets(x):
            if isinstance(x,dict):
                if 'estimated_reported_usage_cost_usd' in x and 'attempts' in x:yield x
                for v in x.values():yield from budgets(v)
            elif isinstance(x,list):
                for v in x:yield from budgets(v)
        bs=list(budgets(verification));self.global_budget=next((b for b in bs if b.get('attempts')==247),None)
        if self.global_budget is None:
            # Dedicated frozen ledger events contain final global budget in some versions.
            events=self.read(IDS+'phase_ledger_events.json');self.global_budget=next((b for b in budgets(events) if b.get('attempts')==247),None)
        b=self.global_budget
        assert b and b['attempts']==247 and b['unknown_usage_attempts']==1
        for name,n,d,unit in [('requests_completed_rate',b['completed'],b['attempts'],'solicitud'),('provider_error_rate',b['failed'],b['attempts'],'solicitud'),('known_cost_additional_ledger_usd',b['estimated_reported_usage_cost_usd'],1,'USD'),('known_cost_including_prior_pilot_usd',b['estimated_reported_usage_cost_usd']+b['previous_synthetic_pilot_estimate_usd'],1,'USD'),('input_tokens',b['input_tokens'],1,'tokens'),('output_tokens',b['output_tokens'],1,'tokens')]:self.add('performance','global_frozen_ledger','all_historical',name,n,d,reference='ledger congelado',unit=unit,missing=1 if 'cost' in name else 0,limitation='Una solicitud histórica con uso desconocido; coste conocido no es factura; snapshots no sumados');self.metrics[-1]['sample_size']=b['attempts']
        for metric in self.metrics:
            if metric['metric']=='known_cost_including_prior_pilot_usd':
                metric['sample_size']=b['attempts']+self.pilot_summary['attempts'];metric['missing']=b['unknown_usage_attempts']+self.pilot_summary['failed_attempt_without_reported_usage'];metric['limitation']+=' Incluye piloto anterior: su fallo inicial tampoco reportó uso.'
    def comparisons(self):
        # Exact McNemar/binomial on discordant pairs, no independent-sample test.
        def paired(ds,a,b,ma,mb):
            ids=sorted(set(a)&set(b)); x=sum(a[k] and not b[k] for k in ids);y=sum(b[k] and not a[k] for k in ids)
            self.paired.append(dict(dataset=ds,model_a=ma,model_b=mb,n=len(ids),a_only=x,b_only=y,both_success=sum(a[k] and b[k] for k in ids),neither=sum(not a[k] and not b[k] for k in ids),difference_b_minus_a=(y-x)/len(ids),mcnemar_exact_p=binomtest(min(x,y),x+y,0.5).pvalue if x+y else 1.0,limitation='Exploratorio; sin ajuste multiplicidad; dependencia por documento; no significación no equivale a equivalencia'))
        j=self.final_inspection
        for key in ['official_contract_valid','positive_complete_grounded_content_local','usable_documental_answer_under_frozen_criteria']:
            a={r['job_id'].split(':')[1]:r[key] for r in j if r['job_id'].startswith('oracle:') and (key=='official_contract_valid' or self.dataset[r['job_id'].split(':')[1]]['oracle_expected_status']=='answer')}
            b={r['job_id'].split(':')[1]:r[key] for r in j if r['job_id'].startswith('retrieved:') and r['job_id'].split(':')[1] in a};paired('final/'+key,a,b,'oracle','retrieved')
        for a,b in itertools.combinations(self.query_flags,2):paired('query_new24',self.query_flags[a],self.query_flags[b],a,b)
        for a,b in itertools.combinations(self.micro_summary['arms'],2):
            aa={r['case_id']:bool(r['positive_meets_local_criteria'] or r['negative_abstention_correct']) for r in self.micro_inspection if r['arm']==a};bb={r['case_id']:bool(r['positive_meets_local_criteria'] or r['negative_abstention_correct']) for r in self.micro_inspection if r['arm']==b};paired('micro6_content_or_abstention',aa,bb,a,b)
        for a,b in itertools.combinations(self.independent,2):
            aa={r['case_id']:bool(r['hit_rate']) for r in self.rank_cases if r['dataset']=='independent22_pages' and r['model']==a and r['k']==5};bb={r['case_id']:bool(r['hit_rate']) for r in self.rank_cases if r['dataset']=='independent22_pages' and r['model']==b and r['k']==5};paired('independent22_hit@5',aa,bb,a,b)
    def unavailable(self):
        reasons={
            'clinical_end_to_end_accuracy':'No hay adjudicación clínica humana independiente de respuestas',
            'human_faithfulness':'Cero revisiones humanas de las salidas',
            'clinical_hallucination_rate':'No existe anotación clínica exhaustiva de afirmaciones; no inferirla de citas válidas o de ausencia de alarmas',
            'global_unsupported_claim_rate':'Los experimentos tienen unidades y referencias distintas; solo P2 e IDs tienen juicios parciales por afirmación',
            'final_claim_hallucination_rate':'Inspección final por respuesta y motivos, sin juicios exhaustivos por afirmación',
            'final_citation_semantic_precision':'Citas técnicas anotadas; no juicio exhaustivo de cada enlace afirmación-cita',
            'final_citation_semantic_recall':'No inventario exhaustivo de evidencias necesarias y enlaces respaldados',
            'final_condition_preservation':'No etiquetas exhaustivas por condición de salida; componentes/anclas no son sustituto',
            'final_negation_preservation':'Solo inspecciones específicas; ausencia de pérdida crítica no es recall de negaciones',
            'final_uncertainty_preservation':'Sin anotación exhaustiva; IDs registra un caso parcial',
            'final_recommendation_strength_preservation':'Sin referencia evaluada exhaustivamente por unidad de fuerza',
            'ROC_AUC_sufficiency':'No probabilidades continuas comparables; etiquetas de estado no son probabilidades',
            'PR_AUC_sufficiency':'No probabilidades continuas; disponible solo AP NLI sintético',
            'actual_end_to_end_latency':'Recuperación y generación medidas por separado, sin cronometraje conjunto',
            'current_CPU_GPU_memory':'No registro homogéneo comparable en estas ejecuciones; no nuevas mediciones',
            'actual_AWS_invoice_cost':'Costes estimados desde uso/tarifas archivadas; una solicitud histórica sin uso conocido',
            'mandatory_condition_context_coverage':'Referencias incluyen condiciones pero no juicios exhaustivos binarios por condición; anclas de componentes no se convierten en cobertura semántica de condiciones',
            'section_retrieval_precision_recall':'Secciones no juzgadas exhaustivamente como unidades relevantes',
            'chunk_retrieval_precision_recall':'Benchmark previo anota páginas; segmento final distinto de chunk del corpus general',
            'semantic_fragment_redundancy':'Solo identidad de página/segmento disponible; no juicios de redundancia semántica',
            'independent_pure_FTS_embedding_RRF_comparison':'Solo ranking final top5 guardado; rangos de candidatos seleccionados no reconstruyen topK completos',
            'holdout_performance':'Holdout protegido expresamente excluido: no abierto ni evaluado',
            'constrained_IDs_backend_quote_exactness':'No representación resuelta aceptada; texto backend no es autoría del modelo',
        }
        for metric,reason in reasons.items():self.add('unavailable','scope_not_evaluable','NA',metric,limitation=reason,reference='sin referencia evaluable')
        self.na_reasons=reasons
    def plot(self):
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'#f7f9fc','axes.facecolor':'white','savefig.facecolor':'#f7f9fc','svg.fonttype':'none'})
        colors=['#146C94','#19A7A0','#E4A11B','#B84A62','#8064A2']
        df=pd.DataFrame(self.metrics);self.frame=df
        def save(fig,name):
            fig.savefig(OUT/'figures'/f'{name}.png',dpi=300,bbox_inches='tight');fig.savefig(OUT/'figures'/f'{name}.svg',bbox_inches='tight');plt.close(fig);self.figures.append(name)
        def bars(ds,metrics,title,name,models=None):
            s=df[(df.dataset==ds)&df.metric.isin(metrics)]
            if models:s=s[s.model.isin(models)]
            p=s.pivot(index='model',columns='metric',values='value').reindex(columns=metrics)
            if p.empty:return
            fig,ax=plt.subplots(figsize=(max(8,len(p)*1.6),4.8));p.plot.bar(ax=ax,color=colors[:len(metrics)],rot=15,width=.75);ax.set_ylim(0,1.14);ax.set_ylabel('Proporción');ax.set_xlabel('');ax.set_title(title,pad=54);ax.legend(fontsize=8,loc='lower left',bbox_to_anchor=(0,1.01),ncol=2)
            for i,model in enumerate(p.index):
                for j,metric in enumerate(metrics):
                    row=s[(s.model==model)&(s.metric==metric)]
                    if row.empty:continue
                    r=row.iloc[0];value=r.value
                    if pd.notna(value):ax.text(i-.375+(j+.5)*.75/len(metrics),value+.02,(f'{value:.3f}\nN={int(r.denominator)}' if r.family=='retrieval' and not metric.startswith('hit_rate') else f'{r.numerator:g}/{r.denominator:g}') if pd.notna(r.numerator) and pd.notna(r.denominator) else f'{value:.2f}',ha='center',fontsize=7,rotation=35)
            for i,model in enumerate(p.index):
                if p.loc[model].isna().all():ax.text(i,.03,'NA\nsin decisiones',ha='center',fontsize=8,color='#586574')
            ax.text(0,-.30,'Referencias de desarrollo según dataset; sin revisión humana de salidas.',transform=ax.transAxes,fontsize=8,color='#586574');save(fig,name)
        # Confusions retain unknown separately.
        sel=[m for m in self.matrices if m['dataset']=='challenge150_suficiencia'];fig,axs=plt.subplots(1,4,figsize=(14,4))
        for ax,m in zip(axs,sel):
            mat=np.array([[m['tn'],m['fp']],[m['fn'],m['tp']]]);ax.imshow(mat,cmap='Blues',vmin=0,vmax=80)
            for (i,j),val in np.ndenumerate(mat):ax.text(j,i,str(val),ha='center',va='center',color='white' if val>40 else '#17324D',fontsize=15)
            ax.set_xticks([0,1],['Insuf.','Suf.']);ax.set_yticks([0,1],['Insuf.','Suf.']);ax.set_xlabel('Predicción');ax.set_title(f"{m['model']}\nDecididos {m['decided']}/150 · unknown {m['unknown']}",fontsize=9)
        axs[0].set_ylabel('Referencia provisional IA');fig.suptitle('Suficiencia: matrices selectivas; unknown queda fuera de las celdas',y=1.04);save(fig,'01_confusion_sufficiency')
        sel=[m for m in self.matrices if m['dataset'].startswith('final12_')];fig,axs=plt.subplots(1,2,figsize=(8,4))
        for ax,m in zip(axs,sel):
            a=np.array([[m['tn'],m['fp']],[m['fn'],m['tp']]]);ax.imshow(a,cmap='Blues',vmin=0,vmax=9)
            for (i,j),val in np.ndenumerate(a):ax.text(j,i,str(val),ha='center',va='center',fontsize=18)
            ax.set_xticks([0,1],['Abstención','Respuesta']);ax.set_yticks([0,1],['Insuf.','Suf.']);ax.set_title(f"{m['dataset']} · N=12");ax.set_xlabel('Estado emitido')
        axs[0].set_ylabel('Referencia del contexto, IA');fig.suptitle('Decidir responder no acredita corrección del contenido',y=1.04);save(fig,'02_confusion_final')
        # Heatmap same six questions, no cross-dataset leaderboard.
        s=df[(df.dataset=='micro6_fictional')&df.metric.isin(['schema_compliance','contract_compliance','positive_complete_grounded','correct_abstention_rate'])];p=s.pivot(index='model',columns='metric',values='value')
        fig,ax=plt.subplots(figsize=(10,4));im=ax.imshow(p.values,cmap='YlGnBu',vmin=0,vmax=1,aspect='auto');ax.set_xticks(range(len(p.columns)),[s.replace('_','\n') for s in p.columns],fontsize=8);ax.set_yticks(range(len(p)),p.index)
        for i,model in enumerate(p.index):
            for j,metric in enumerate(p.columns):
                r=s[(s.model==model)&(s.metric==metric)].iloc[0];ax.text(j,i,f'{int(r.numerator)}/{int(r.denominator)}',ha='center',va='center',color='white' if r.value>.7 else '#17324D')
        ax.set_title('Microbenchmark emparejado · seis reglas ficticias · inspección IA');fig.colorbar(im,ax=ax,label='Proporción');save(fig,'03_heatmap_micro')
        bars('challenge150_suficiencia',['precision','recall_sensitivity','F1'],'Suficiencia: métricas entre decisiones emitidas','04_precision_recall_F1')
        ranks=pd.DataFrame(self.rank_cases)
        for metric,name in [('precision','05_precision_at_k'),('recall','06_recall_at_k'),('hit_rate','07_hit_rate_at_k')]:
            fig,ax=plt.subplots(figsize=(9,5));sub=ranks[ranks.dataset=='final_original8_segments']
            for i,(model,g) in enumerate(sub.groupby('model')):
                av=g.groupby('k')[metric].mean();ax.plot(av.index,av.values,'o-',label=model,color=colors[i]);
            ax.set_xticks([1,3,5,10]);ax.set_ylim(-.03,1.06);ax.set_xlabel('K');ax.set_ylabel(metric+'@K');ax.set_title('Ranking archivado · ocho positivos originales · segmentos');ax.legend(fontsize=8);ax.text(0,-.20,'No anotado = sin crédito. Diagnóstico retrospectivo; una publicación, etiquetas IA.',transform=ax.transAxes,fontsize=8);save(fig,name)
        bars('final_original8_segments',['MRR@10','nDCG@10','MAP@10'],'Ranking archivado · N=8 · relevancia binaria por segmento','08_MRR_nDCG_MAP')
        bars('independent22_pages',['hit_rate@5','recall@5','nDCG@5'],'Benchmark de páginas · N=22 · configuraciones híbridas A–D','09_independent_retrieval')
        # Oracle/Retrieved final, correct denominators retained.
        metrics=['schema_compliance','contract_compliance','original8_complete_grounded','usable_positive_rate'];sub=df[df.dataset.isin(['final12_oracle','final12_retrieved'])&df.metric.isin(metrics)];p=sub.pivot(index='metric',columns='dataset',values='value').reindex(metrics)
        fig,ax=plt.subplots(figsize=(10,5));p.plot.bar(ax=ax,color=colors[:2],rot=0);ax.set_xticklabels(['Esquema','Contrato','Contenido\n8 positivos originales','Positivos\nutilizables']);ax.set_ylim(0,1.15);ax.set_title('Oracle vs Retrieved · mismas 12 preguntas · Haiku 4.5 nativo');ax.set_xlabel('');ax.set_ylabel('Proporción');ax.legend(['Oracle','Retrieved'])
        for i,metric in enumerate(metrics):
            for j,ds in enumerate(['final12_oracle','final12_retrieved']):
                r=sub[(sub.dataset==ds)&(sub.metric==metric)].iloc[0];ax.text(i+(-.125 if j==0 else .125),r.value+.03,f'{int(r.numerator)}/{int(r.denominator)}',ha='center',fontsize=9)
        ax.text(0,-.22,'E12 cambia de respondibilidad entre contextos: utilidad 0/8 frente a 1/9; no comparación directa de esas proporciones.',transform=ax.transAxes,fontsize=8);save(fig,'10_oracle_vs_retrieved')
        # Semantic claim evaluation only where judgments exist.
        sub=df[df.dataset.isin(['P2_generation_6','P2_generation_neutral_6'])&df.metric.isin(['claim_faithfulness','answer_completeness','condition_preservation'])];p=sub.pivot(index='metric',columns='dataset',values='value');fig,ax=plt.subplots(figsize=(9,5));p.plot.bar(ax=ax,color=colors[:2],rot=10);ax.set_ylim(0,1.15);ax.set_title('Nova P2 · respaldo, hechos cubiertos y condiciones · juicios IA');ax.set_xlabel('');ax.set_ylabel('Proporción');
        for patch in ax.patches:
            if np.isfinite(patch.get_height()):ax.text(patch.get_x()+patch.get_width()/2,patch.get_height()+.02,f'{patch.get_height():.0%}',ha='center',fontsize=8)
        ax.text(0,-.30,'Afirmaciones 4/4 por variante; hechos 4/5 guiado y 3/5 neutral; condiciones 1/3 en ambas.',transform=ax.transAxes,fontsize=8);save(fig,'11_faithfulness_completeness')
        # Quote exactness bar includes Wilson descriptive intervals for citation proportions.
        sub=df[df.dataset.isin(['final12_oracle','final12_retrieved'])&(df.metric=='citation_exact_resolvable_rate')];fig,ax=plt.subplots(figsize=(7,4))
        for i,(_,r) in enumerate(sub.iterrows()):
            ax.bar(i,r.value,color=colors[i],width=.55);ax.errorbar(i,r.value,yerr=[[r.value-r.ci95_low],[r.ci95_high-r.value]],color='#17324D',capsize=4);ax.text(i,r.ci95_high+.03,f'{int(r.numerator)}/{int(r.denominator)}',ha='center')
        ax.set_xticks([0,1],['Oracle','Retrieved']);ax.set_ylim(0,1);ax.set_ylabel('Citas exactas y resolubles / citas emitidas');ax.set_title('Citas técnicas · no prueba automática de fidelidad');ax.text(0,-.22,'IC Wilson descriptivo: citas agrupadas por pregunta/documento, sin independencia.',transform=ax.transAxes,fontsize=8);save(fig,'12_citation_quality')
        err=pd.DataFrame(self.errors);s=err[err.dataset.str.startswith('final12')];p=s.groupby(['error','dataset']).size().unstack(fill_value=0);fig,ax=plt.subplots(figsize=(10,5));p.plot.barh(ax=ax,color=colors[:2]);ax.set_xlabel('Casos con fallo / 12 por condición');ax.set_ylabel('');ax.set_title('Errores finales · categorías superpuestas, no sumar como casos únicos');save(fig,'13_error_distribution')
        a=pd.DataFrame(self.abstentions);a=a[a.dataset.isin(['final12_oracle','final12_retrieved'])];p=a.pivot(index='dataset',columns='category',values='count');p=p.loc[:,p.sum()>0];fig,ax=plt.subplots(figsize=(11,4));p.plot.barh(stacked=True,ax=ax,color=colors);ax.set_xlabel('Preguntas · N=12 por condición');ax.set_ylabel('');ax.set_title('Abstención y contenido completo/fundamentado · inspección IA');ax.legend(fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.2));save(fig,'14_abstention_categories')
        # Non-causal intersections, no fictitious loss waterfall across incompatible denominators.
        fig,ax=plt.subplots(figsize=(10,5));stages=['Evidencia seleccionada','Componentes disponibles','Respuesta emitida','Esquema válido','Contenido completo','Contrato + contenido']
        for i,cond in enumerate(['oracle','retrieved']):
            js=[j for j in self.final_inspection if j['job_id'].startswith(cond+':') and self.dataset[j['job_id'].split(':')[1]]['oracle_expected_status']=='answer']; vals=[8,8,sum(j['observed_status']=='answer' for j in js),8,sum(j['positive_complete_grounded_content_local'] for j in js),sum(j['usable_documental_answer_under_frozen_criteria'] for j in js)]
            ax.plot(range(6),vals,'o-',label=cond,color=colors[i]);
            for k,v in enumerate(vals):ax.annotate(f'{v}/8',(k,v),xytext=(0,8 if i==0 else -16),textcoords='offset points',ha='center',fontsize=9)
        ax.set_xticks(range(6),stages,rotation=12);ax.set_ylim(-.6,9.3);ax.set_ylabel('Positivos originales · mismo denominador 8');ax.set_title('Pérdidas observadas por dimensión · esquema no depende del contenido');ax.legend();ax.text(0,-.25,'Comprensión no aislada; ranking/contexto con evidencia completa. No es un embudo causal monotónico.',transform=ax.transAxes,fontsize=8);save(fig,'15_pipeline_dimensions')
        fig,ax=plt.subplots(figsize=(8,5))
        for i,(arm,s) in enumerate(sorted(self.micro_summary['arms'].items())):
            x=s['estimated_usage_cost_usd']/6;y=s['positive_local_AI_complete_and_grounded']['n']/3;ax.scatter(x,y,s=100,color=colors[i]);ax.annotate(arm+' · '+str(s['positive_local_AI_complete_and_grounded']['n'])+'/3',(x,y),xytext=(8,8 if i%2 else -18),textcoords='offset points',fontsize=8)
        ax.set_ylim(.15,1.15);ax.set_xlim(0,.0032);ax.set_xlabel('USD estimados / solicitud · seis por brazo');ax.set_ylabel('Positivos completos / tres (IA)');ax.set_title('Coste y contenido · microbenchmark emparejado');save(fig,'16_cost_quality')
        l=pd.DataFrame(self.latencies);l=l[l.dataset.isin(['micro6_fictional','final12_oracle','final12_retrieved','human13_local_generation'])];fig,ax=plt.subplots(figsize=(11,5));xx=np.arange(len(l));ax.errorbar(l['median'],xx,xerr=[l['median']-l['min'],l['max']-l['median']],fmt='o',color=colors[0],capsize=3);ax.set_yticks(xx,[f'{r.model} · {r.dataset} · N={r.n}' for r in l.itertuples()],fontsize=8);ax.set_xlabel('Segundos · mediana y rango observado');ax.set_title('Latencia de generación · experimentos distintos, sin ranking causal');save(fig,'17_latency')
        # Historical states shown in separate panels: incompatible denominators never pooled.
        fig,axs=plt.subplots(1,4,figsize=(13,4),sharey=True)
        stages=[('Piloto sintético\n12 intentos',11,12),('Prompt histórico\n17 respuestas',0,17),('Micro estructural\n24 respuestas',24,24),('Final documental\n24 respuestas',24,24)]
        for ax,(title,n,d) in zip(axs,stages):ax.bar([0],[n/d],color=colors[0]);ax.set_ylim(0,1.15);ax.set_xticks([]);ax.set_title(title,fontsize=9);ax.text(0,n/d+.03,f'{n}/{d}',ha='center')
        axs[0].set_ylabel('Disponibilidad (piloto) / validez estructural (resto)');fig.suptitle('Cronología descriptiva · NO curva de mejora en el mismo benchmark',y=1.04);save(fig,'18_history_scopes')
        fig,axs=plt.subplots(1,2,figsize=(10,4))
        for label in ('entailment','contradiction'):
            y=[r['expected_relation']==label for r in self.nli];ss=[r['scores'][label] for r in self.nli];fpr,tpr,_=roc_curve(y,ss);pre,rec,_=precision_recall_curve(y,ss);axs[0].plot(fpr,tpr,label=label);axs[1].plot(rec,pre,label=label)
        axs[0].plot([0,1],[0,1],'--',color='gray');axs[0].set(xlabel='FPR',ylabel='Sensitivity',title='ROC · NLI sintético N=20');axs[1].set(xlabel='Recall',ylabel='Precision',title='Precision–Recall · NLI sintético N=20')
        for ax in axs:ax.legend(fontsize=8)
        save(fig,'19_NLI_continuous_curves')
    def export(self):
        def clean(x):
            if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
            if isinstance(x,(list,tuple)):return [clean(v) for v in x]
            if isinstance(x,(np.integer,)):return int(x)
            if isinstance(x,(np.floating,float)):return float(x) if math.isfinite(x) else None
            if isinstance(x,(np.bool_,)):return bool(x)
            return x
        def dump(name,x):(OUT/name).write_text(json.dumps(clean(x),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        # Ensure input bytes remain untouched. Holdout is never read for integrity checks.
        for p,h in self.inputs.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
        from metric_definitions import definition
        for row in self.metrics:row['definition']=definition(row)
        df=pd.DataFrame(self.metrics)
        # Explicit sample N differs from algebraic denominators for F1/F2.
        for m in self.matrices:
            mask=(df.dataset==m['dataset'])&(df.model==m['model'])&(df.family=='classification');df.loc[mask,'sample_size']=m['observed']
        self.frame=df
        df.to_csv(OUT/'evaluation_metrics.csv',index=False,na_rep='NA')
        for fam,name in [('retrieval','retrieval_metrics.csv'),('generation','generation_metrics.csv')]:df[df.family==fam].to_csv(OUT/name,index=False,na_rep='NA')
        for rs,name in [(self.matrices,'confusion_matrices.csv'),(self.errors,'error_analysis.csv'),(self.latencies,'performance_metrics.csv'),(self.abstentions,'abstention_distribution.csv'),(self.rank_cases,'retrieval_per_query.csv'),(self.paired,'paired_comparisons.csv')]:pd.DataFrame(rs).to_csv(OUT/name,index=False,na_rep='NA')
        dump('evaluation_metrics.json',dict(schema_version=1,date='2026-12-06',offline_only=True,new_inferences=0,holdout_opened=False,metrics=df.to_dict('records'),confusion_matrices=self.matrices,paired_comparisons=self.paired,global_budget=self.global_budget,unavailable=self.na_reasons))
        dump('classification_reports.json',self.reports)
        dump('input_manifest.json',dict(inputs=self.inputs,files_read=len(self.inputs),integrity_verified=True,scope='Only explicitly selected frozen development artifacts; protected holdout excluded',inventory=self.inventory))
        import importlib.metadata
        versions={n:importlib.metadata.version(n) for n in ['numpy','pandas','matplotlib','scikit-learn','nbformat','nbclient','ipykernel','scipy']}
        dump('environment.json',dict(python=sys.version,platform=platform.platform(),packages=versions))
        (OUT/'requirements-evaluation.txt').write_text('\n'.join(f'{k}=={v}' for k,v in versions.items())+'\n')
        self.report()
        dump('verification.json',dict(input_files_checked=len(self.inputs),input_hashes_unchanged=True,metrics_rows=len(df),confusion_matrices=len(self.matrices),figures_png=len(self.figures),figures_svg=len(self.figures),final_originals_cross_checked=True,new_remote_inferences=0,new_local_inferences=0,new_AWS_cost=0,holdout_read=False,historical_results_modified=False,clinical_generation_enabled=False))
        return df
    def report(self):
        df=self.frame
        def val(ds,model,metric):
            r=df[(df.dataset==ds)&(df.model==model)&(df.metric==metric)].iloc[0];return r
        def fmt(x):return 'NA' if pd.isna(x) else f'{x:.4f}'
        def table(frame,cols):
            return '| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+'\n'.join('| '+' | '.join(str(v).replace('|','/').replace('\n',' ') for v in row)+' |' for row in frame[cols].astype(object).fillna('NA').itertuples(index=False,name=None))+'\n'
        text='''# Dental AI — evaluación integral offline

Fecha de corte: 6 de diciembre de 2026. **No existe una precisión clínica global demostrada.** La evaluación describe concordancia con referencias de desarrollo, estructura y utilidad documental en muestras limitadas. Cero inferencias nuevas, cero llamadas AWS, cero modificaciones del corpus/índices, históricos, referencias, guardas o ReviewStore. Holdout protegido no abierto ni evaluado. No se crearon commits ni se publicó el repositorio.

## Resultado ejecutivo

Haiku 4.5 nativo produce 24/24 salidas con esquema válido en el experimento documental final. Sin embargo, solo 4/12 Oracle y 6/12 Retrieved cumplen el contrato completo. El contenido es completo y fundamentado en 6/8 positivos originales en ambas condiciones, pero los positivos utilizables son 0/8 y 1/9 respectivamente. Retrieved E12 pasa a ser respondible por evidencia adicional; no se presenta 7/9 como mejora directa sobre 6/8.

La recuperación final obtiene Hit@3 8/8, MRR 7,5/8 = 0,9375, recall de segmentos seleccionados 9/9 y componentes disponibles 20/20 en los ocho positivos originales. **El principal límite observado está en el contrato de referencias/citas y en la completitud, con una abstención innecesaria; no en la falta de recuperación para esos ocho casos.** La interpretación corresponde a una publicación y a referencias provisionales IA.

## Definiciones y unidades

Clase positiva de suficiencia: evidencia suficiente para responder. Clase negativa: insuficiente. Unknown/clarification se mantienen como no decisión y se excluyen de la matriz selectiva, con cobertura visible; el recall global con abstención cuenta oportunidades positivas no satisfechas sin convertir unknown en una etiqueta negativa. La detección histórica de incompatibilidad es otra tarea y declara su propia clase positiva.

- Accuracy=(TP+TN)/N decidido. Precision=TP/(TP+FP). Recall=TP/(TP+FN). Specificity=TN/(TN+FP).
- F1=2TP/(2TP+FP+FN). F2=5TP/(5TP+4FN+FP). Balanced Accuracy=(Recall+Specificity)/2. MCC=(TP·TN−FP·FN)/√[(TP+FP)(TP+FN)(TN+FP)(TN+FN)]. FPR=FP/(FP+TN), FNR=FN/(FN+TP), NPV=TN/(TN+FN). Denominadores degenerados devuelven NA, incluso MCC.
- Cobertura de decisión=N decidido/N observado; unknown rate=N sin decisión/N. Selective risk de clasificación=(FP+FN)/N decidido. Clasificar sufficient no autoriza generación: históricamente la guarda mantiene cero autorizaciones clínicas.
- Answer rate=N respuestas/N; correct abstention=TN/(TN+FP); incorrect abstention=FN/(TP+FN); false answer=FP/(TN+FP); abstention precision=TN/(TN+FN); abstention recall=TN/(TN+FP); abstention F1=2TN/(2TN+FN+FP). Responder a una pregunta respondible no prueba corrección del contenido.
- Cobertura útil=positivos contestados completos/fundamentados/N consultas. Selective accuracy de contenido=positivos contestados completos/fundamentados/N respuestas emitidas. Selective risk de contenido=errores de contenido o respuesta a negativos/N respuestas emitidas. Solo se calcula con juicios completos de las respuestas emitidas. La tabla de distribución añade una categoría explícita sin juicio cuando falta revisión de contenido.
- Precision@K=unidades anotadas distintas recuperadas/K; Recall@K=unidades anotadas recuperadas/total de referencia; Hit@K=consultas con ≥1 referencia encontrada/N. MRR@K=media del inverso del primer rango relevante, truncado a K. AP@K=Σ precision en posiciones relevantes / total de unidades relevantes anotadas; MAP@K=media de AP@K. nDCG@K usa relevancia **binaria**, descuento log2(rango+1) y ranking ideal de min(K, referencias). Sin etiquetas graduadas no se inventan grados.
- Unidades distintas: documento, página en posiciones de chunks y segmento. Una página solo aporta crédito una vez; no anotado significa sin crédito, sin afirmar irrelevancia. Los juicios son incompletos, por lo que las métricas describen recuperación de las referencias seleccionadas. No se deduce chunk relevance de una etiqueta de página. Redundancia por página=1−páginas distintas/fragmentos devueltos; no mide redundancia semántica. Diversidad documental=fuentes distintas por consulta. Cobertura documental=fuentes de referencia recuperadas/fuentes anotadas. Los casos sin resultados reciben cero hits; @10 es NA donde solo existen cinco posiciones guardadas.
- JSON validity=objetos JSON originales estrictos válidos/respuestas recibidas; en Tool Use, cumplimiento de estructura en argumentos nativos, no JSON textual inventado. Schema compliance=salidas conformes al esquema/respuestas recibidas. Contract compliance=contrato completo válido/respuestas recibidas. Availability=respuestas obtenidas/intentos. Provider errors=fallos proveedor/intentos; rechazo de contrato no es error de proveedor.
- Faithfulness de P2=afirmaciones plenamente respaldadas/afirmaciones con juicio; relevance=afirmaciones pertinentes/afirmaciones con juicio; completeness=hechos requeridos cubiertos/hechos de referencia evaluados; unsupported/contradiction=afirmaciones con esa relación/afirmaciones juzgadas. Son juicios IA archivados. Completitud final se mide también por respuesta y componente, nunca se mezcla con hechos P2.
- Cita existente=cita con evidencia presente; resoluble=ref exacta en registro; exacta=quote literal en el texto de esa ref; pertinente=responde a la pregunta; respaldo semántico=el texto citado sostiene la afirmación. Las tres últimas condiciones semánticas no se deducen de una cita resoluble. Precisión semántica P2=enlaces citados respaldados/enlaces juzgados. Cita literal en cualquier contexto es solo diagnóstico. El backend no recibe crédito como generación de citas del modelo.
- Preservación de condiciones/negaciones P2=grupos conservados/grupos evaluados. Sin anotación exhaustiva no se calculan tasas generales de incertidumbre o fuerza de recomendación. Respuesta utilizable=contenido completo/fundamentado Y contrato; E2E documental=positivo utilizable O abstención con estado, motivo íntegro y contrato. No equivale a aprobación clínica.

Todos los CSV largos conservan valor, numerador, denominador, N, unidad, referencia, faltantes, exclusiones y limitación. Para medias, el numerador es la suma de valores por consulta y el denominador su N; F1/F2 usan denominadores algebraicos y N separado. Wilson se aplica a proporciones binarias; no a F1, MCC o medias de ranking. Los IC son descriptivos: no corrigen dependencia por pregunta/documento, ni legitiman extrapolación clínica.

## Clasificación y suficiencia

'''
        select=df[(df.family=='classification') & df.dataset.isin(['challenge150_suficiencia','human13_suficiencia','P0_24/all_preregistered','final12_oracle','final12_retrieved','human13_local_generation']) & df.metric.isin(['precision','recall_sensitivity','F1','accuracy','decision_coverage','global_positive_recall_with_unknown_abstention'])]
        text+=table(select,['dataset','model','metric','value','numerator','denominator','sample_size','reference_type'])
        text+='\nAcuerdo de comprensión de consultas (membresía histórica y coincidencia exacta de conjunto separadas):\n\n'+table(df[(df.family=='query')],['dataset','model','metric','value','numerator','denominator'])
        text+='\nIntervalos Wilson de tasas finales (descriptivos, sin corregir dependencia):\n\n'+table(df[df.dataset.isin(['final12_oracle','final12_retrieved']) & df.metric.isin(['contract_compliance','usable_positive_rate','correct_abstention_rate'])],['dataset','metric','numerator','denominator','ci95_low','ci95_high'])
        text+='\nEn challenge150, las matrices A–D son selectivas. El híbrido D decide 105/150 (70%); su precision es 21/37, recall selectivo 21/51 y F1 42/88, mientras el recall de positivos sobre todo el challenge es 21/51. No se publicita el recall selectivo omitiendo la cobertura. Qwen juez C decide 150/150 y tiene 21 TP, 61 FP, 38 TN y 30 FN. El conservador A no decide: accuracy selectiva NA, no 66%.\n\nLa referencia humana contiene 13 casos, 10 suficientes y 3 negativos; Nova archivado solo cubre 3 positivos y ningún negativo. No admite estimar especificidad, ni compararlo sobre 3 casos contra Qwen sobre 13 como si fuera el mismo benchmark. El informe de scikit-learn se exporta en classification_reports.json, con indefinidos como null.\n\n## Recuperación\n\n'
        sel=df[(df.family=='retrieval')&df.metric.isin(['precision@5','recall@5','hit_rate@5','MRR@5','nDCG@5','MAP@5','hit_rate@3','selected_segment_recall','component_availability'])]
        text+=table(sel,['dataset','model','metric','value','numerator','denominator'])
        text+='''
En el ranking archivado final, FTS5 obtiene Hit@3 2/8, embeddings 8/8, RRF 8/8 y reranking 8/8. MRR@10: 0,3021; 0,8125; 0,8750; 0,9375 respectivamente. El score híbrido retrospectivo y reranking empatan en esta muestra. No es superioridad clínica ni causal.

A–D son configuraciones híbridas con cambios de índice, candidatos y diversidad. En independent22, D maximiza Recall@5/Hit@5 (18/22=81,82%) y nDCG@5 (0,6017), mientras C tiene el mayor MRR@5 (0,5924); no hay ganador universal. E2_lexical histórico significa expansión léxica sobre un híbrido, no FTS5 puro.

En final_original8, FTS5 y embedding se reconstruyen de rangos completos guardados (20 candidatos vectoriales y lista léxica consecutiva). RRF se calcula de esos rangos con k=60 y orden estable vector→léxico. hybrid_score_diagnostic ordena score coseno + 0,10·RRF normalizado: es un diagnóstico retrospectivo del score, no una nueva ejecución ni una ablación causal preregistrada. Reranking usa el orden final congelado. No se infieren latencias separadas para estos componentes. El contexto seleccionado incorpora un límite de tamaño y no se confunde con los tres primeros del ranking.

## Generación por experimento

'''
        sel=df[(df.family=='generation')&df.metric.isin(['response_availability','schema_compliance','contract_compliance','positive_complete_grounded','usable_positive_rate','answer_complete_grounded','claim_faithfulness','answer_completeness','condition_preservation','unsupported_claim_rate'])]
        text+=table(sel,['dataset','model','metric','value','numerator','denominator','reference_type'])
        text+='''
Qwen3:1.7B produce 13/13 esquemas crudos válidos, 3/13 alineaciones de citas y 0/13 contratos completos, absteniéndose 13/13 pese a 10 contextos positivos humanos. Las abstenciones con claims violan el contrato. No hubo revisión humana de la semántica de esas salidas.

El benchmark antiguo por prompt produjo 0/17 JSON originales válidos entre respuestas, con un fallo de proveedor adicional; no se retiran fences para rescatar las métricas. El microbenchmark es otro dataset/mecanismo: los cuatro brazos obtienen 6/6 estructura y contrato. Inspección IA: Nova Tool 1/3 positivos completos; Haiku nativo, Tool y Strict Tool 3/3. Strict Tool responde con otra fuente en M05 y solo acierta 2/3 abstenciones; las demás modalidades 3/3. Se conserva la diferencia entre el proxy léxico congelado (Haiku nativo 2/3) y el juicio semántico IA (3/3), sin reescribir regex o salidas.

IDs restringidos: 1/6 ejecutado, 5 sin ejecutar por STOP. JSON/esquema 1/1; contrato resuelto 0/1 por repetir E002 entre dos claims. Dos selecciones son existentes y pertinentes; cero IDs necesarios omitidos o extras irrelevantes. Semántica IA: 1/2 claims plenamente respaldado y 1/2 parcial por fortalecer modalidad. No se clasifica el parcial como alucinación completa ni se atribuye literalidad backend al modelo. Dos negativos previstos sin evaluar: abstención NA.

## Abstenciones

'''
        text+=table(pd.DataFrame(self.abstentions),['dataset','model','category','count','denominator','reference_type'])
        text+='\nOracle: estado de abstención correcto 4/4; estado y motivo íntegro 3/4. Retrieved: 3/3 y 3/3. No hay respuestas a contextos negativos en el experimento final; sí una abstención innecesaria entre 9 positivos Retrieved. Las respuestas respondibles correctas de esta distribución significan contenido completo/fundamentado, sin exigir contrato; utilidad con contrato se presenta aparte.\n\n## Citas y afirmaciones no fundamentadas\n\n'
        sel=df[df.metric.isin(['citation_resolvable_rate','citation_exact_resolvable_rate','quote_occurs_anywhere_diagnostic','claims_with_citation','claims_with_exact_resolvable_citation','citation_semantic_precision','citation_semantic_recall_emitted_claims','unsupported_claim_rate','contradiction_rate','fully_supported_claim_rate','partially_supported_claim_rate'])]
        text+=table(sel,['dataset','model','metric','value','numerator','denominator','unit','reference_type'])
        text+='''
En final, 0/19 citas Oracle y 12/25 Retrieved son exactas y resolubles; total 12/44. Hay 35/44 textos literales presentes en algún contexto como diagnóstico separado, sin reparar refs. La tasa general de afirmaciones no fundamentadas es NA. P2 observa 0/4 no respaldadas por variante, con juicio IA y cobertura reducida; el caso IDs tiene una afirmación parcial entre dos. No se suman esas poblaciones incompatibles.

## Oracle, etapas y atribución

En ocho positivos originales hay evidencia y 20/20 componentes presentes. La comprensión de consultas no se aisló experimentalmente en este tramo: NA como etapa causal. Ranking y contexto tienen respaldo archivado; no son prueba de relevancia exhaustiva. La generación mantiene esquema 8/8 y contenido completo 6/8 por condición. El contrato de citas reduce a 0/8 Oracle y 1/8 Retrieved en ese mismo subconjunto; en el total respondible Retrieved es 1/9. Las dimensiones no forman un embudo monotónico: esquema puede ser válido aunque el contenido esté incompleto. El diagrama conserva N=8 y declara esta limitación.

Éxito E2E documental, contando además abstenciones con motivo íntegro y contrato: Oracle 3/12 y Retrieved 4/12; esta métrica no convierte abstenciones en respuestas positivas útiles.

La regla de E02 exige más detalles que la formulación literal de la pregunta; el contador congelado no se suaviza, pero se reconoce esta ambigüedad. E08 Oracle omite un matiz/negación; E07 Retrieved se abstiene pese a tener evidencia. No se atribuye al modelo la elección de contratos o de referencias; el rechazo de IDs depende de una regla global congelada del diseño.

## Comparaciones emparejadas y estadística

'''
        text+=table(pd.DataFrame(self.paired),['dataset','model_a','model_b','n','a_only','b_only','difference_b_minus_a','mcnemar_exact_p'])
        text+='''
Comparaciones válidas: estados/contratos Oracle–Retrieved en 12 preguntas compartidas, contenido y utilidad en los ocho positivos originales; cuatro brazos en las mismas seis reglas; A–D en las mismas 22 consultas; query understanding en las mismas 24. E12 cambia de referencia por contexto, por lo que la exactitud de estado mide adecuación a contextos distintos. Query understanding usa una salida multietiqueta: se calculan macro/micro/weighted por tema y se conserva la membresía histórica (16/24 baseline, 5/24 NLI, 15/24 Qwen, 19/24 merge, 23/24 Nova). La coincidencia exacta de todos los temas es otra métrica; no se elimina un tema extra para elevar el resultado. NLI sintético permite curvas ROC y PR porque conserva scores continuos, sin interpretarlos como probabilidades calibradas.

No hay comparación clínica válida Qwen–Nova–Haiku sobre datasets diferentes.

McNemar exacto usa solo pares discordantes; no se realizan inferencias fuertes, ni se afirma equivalencia por p grande. Hay multiplicidad no ajustada. Los 24 outputs finales proceden de 12 preguntas, los 24 del micro de seis reglas repetidas. El experimento final proviene de un único documento; benchmark independiente comparte documentos y páginas; challenge tiene 150 pares en cinco documentos y 91 páginas. La independencia por secciones/semántica no está demostrada. No hay base para un IC poblacional clínico o para bootstrap por documento con un solo documento final.

## Rendimiento y costes

'''
        text+=table(pd.DataFrame(self.latencies),['dataset','model','scope','n','mean','median','std','p90','p95','p99','min','max'])
        sel=df[(df.family=='performance')&df.metric.isin(['cost_total_reported_usd','cost_mean_known_request_usd','cost_per_usable_answer_usd','input_tokens','output_tokens'])]
        text+='\n'+table(sel,['dataset','model','metric','value','numerator','denominator','missing'])
        text+='''
Oracle: 0,0382294 USD; Retrieved: 0,0526262 USD; total final 0,0908556 USD. Coste por respuesta utilizable: Oracle NA (ninguna), Retrieved 0,0526262 USD (todo el brazo / 1). Latencia cliente p50 2,892 s y 3,231 s; p95 empírico 3,881 s y 3,946 s, con N=12 por condición. No es latencia E2E: recuperación local se midió aparte. En N pequeños p95 suele coincidir con el máximo; p99 se deja NA si N<100. No se inventan memoria/CPU/GPU.

Cierre acumulado documentado: 247 intentos, 245 completados, 2 fallos; uso conocido 0,308822657 USD en ledger adicional, una solicitud histórica sin uso conocido. Piloto anterior 0,0098648 USD separado: suma de estimaciones conocidas 0,318687457 USD, sin duplicar snapshots ni considerarla factura. El piloto inicial también tiene un fallo sin uso reportado: no se imputa cero a ese dato. Reservas 1,527514516 USD no son gasto. Esta evaluación añade **0 USD de inferencia**. Consultar el snapshot final y registros de fase; no se imputan los usos desconocidos a cero.

## No evaluable y exclusiones

'''
        for k,v in self.na_reasons.items():text+=f'- **{k}**: NA. {v}.\n'
        text+='''
Se excluyen holdout, duplicados/snapshots superseded como réplicas independientes, seis controles y dos casos future_abstention del benchmark de ranking (30 casos totales, 22 con etiquetas de recuperación), labels clínicos indeterminados en detección de incompatibilidad, unknown de matrices selectivas y errores de proveedor de métricas de contenido recibido. Todos quedan declarados: no se borran del denominador de disponibilidad. En IDs se reportan cinco no ejecutados, no cinco fallos. La disponibilidad parcial de Nova sobre referencias humanas no es unknown observado.

## Respuestas para la defensa

1. **Precision del sistema:** no una cifra global. Suficiencia Nova P0: 11/12=91,67% en su muestra mixta preregistrada de 24; el challenge150 y el experimento final son tareas distintas. Retrieved final tiene precisión de decisión 8/8, sin acreditar corrección o utilidad de contenido.
2. **Recall:** Nova P0 11/11=100%; Retrieved final, decisión de responder 8/9=88,89%. No extrapolables a sensibilidad clínica.
3. **F1:** Nova P0 22/23=95,65%; decisión Retrieved final 16/17=94,12%. No es F1 de afirmaciones correctas.
4. **Accuracy:** Nova P0 23/24=95,83%; estado Retrieved 11/12=91,67%; utilidad documental final mucho menor.
5. **Recuperación:** final Hit@3 8/8, MRR 0,9375, segmentos 9/9 y componentes 20/20; benchmark previo A–D por separado.
6. **Generadores:** Qwen 0/13 contratos; Nova P2 5/6 guiado, 4/6 neutral; micro Nova 1/3 positivos IA, Haiku tres modalidades 3/3, Strict falla un negativo; final Haiku 4/12 y 6/12 contratos.
7. **Comparaciones válidas:** únicamente las emparejadas dentro de dataset/contextos definidos. No ranking global de modelos.
8. **Afirmaciones no fundamentadas:** tasa global NA; P2 0/4 por variante según IA, IDs 1/2 parcial. No prueba ausencia de alucinación clínica.
9. **Citas:** 0/19 Oracle y 12/25 Retrieved exactas/resolubles; respaldo semántico por cita final NA.
10. **Abstención correcta:** final estado 4/4 y 3/3; motivo íntegro 3/4 y 3/3, según IA.
11. **Respuestas utilizables:** 0/8 Oracle y 1/9 Retrieved entre respondibles; por todas las consultas 0/12 y 1/12.
12. **Cuello de botella:** contrato de refs/citas y completitud, con una abstención innecesaria; diseño del contrato también contribuye.
13. **Coste/latencia:** final 0,0908556 USD; p50 2,892/3,231 s de inferencia, sin cronometraje E2E conjunto. Análisis nuevo sin coste AWS.
14. **NA:** métricas clínicas humanas, alucinación global, semántica de todas las citas, curvas de suficiencia, latencia E2E, recursos homogéneos y holdout, por falta de datos o restricción.
15. **Presentable:** las fracciones congeladas verificadas, matrices con cobertura, comparaciones emparejadas, ranking por nivel y costes estimados etiquetados.
16. **Límites:** desarrollo, referencias IA salvo suficiencia humana de 13 contextos, cero revisión humana de outputs, muestras pequeñas/dependientes y publicación única final. No generalización clínica, despliegue o autorización de generación.

## Reproducción y artefactos

Ejecutar Dental_AI_Model_Evaluation.ipynb de principio a fin con un kernel que tenga las versiones de requirements-evaluation.txt, o `python evaluation/offline_evaluation.py`. No importa módulos operativos, no accede a .env ni SDK AWS, no abre índices para recuperar, no hace inferencias. El lector solo admite artefactos de data y bloquea rutas holdout/protected/lockbox. input_manifest.json registra SHA-256 de cada archivo leído y los verifica al terminar. Las figuras se exportan en PNG 300 dpi y SVG. Los cuadros completos y comparaciones están en los CSV; los juicios originales permanecen intactos.

## Tabla ejecutiva final

'''
        sel=df[((df.dataset.isin(['final12_oracle','final12_retrieved']))&df.metric.isin(['schema_compliance','contract_compliance','original8_complete_grounded','usable_positive_rate','citation_exact_resolvable_rate','correct_abstention_rate','abstention_reason_fidelity']))|((df.dataset=='final_original8_segments')&(df.model=='reranking')&df.metric.isin(['hit_rate@3','MRR@10']))|((df.dataset=='P0_24/all_preregistered')&(df.model=='Nova2')&df.metric.isin(['precision','recall_sensitivity','F1','accuracy']))].copy()
        sel=sel.rename(columns={'metric':'Métrica','value':'Valor','numerator':'Numerador','denominator':'Denominador','dataset':'Dataset','model':'Modelo','reference_type':'Tipo de referencia','limitation':'Limitación'})
        text+=table(sel,['Métrica','Valor','Numerador','Denominador','Dataset','Modelo','Tipo de referencia','Limitación'])
        (OUT/'METRICS_REPORT.md').write_text(text)

def run():
    v=Evaluation()
    for name in ['audit_classification','queries_and_nli','retrieval','historical_summaries','generation','comparisons','unavailable','plot','export']:
        print(name,flush=True);getattr(v,name)()
    print(f'Completed: {len(v.metrics)} metrics, {len(v.figures)} figure pairs, {len(v.inputs)} frozen inputs')
    return v
if __name__=='__main__':run()
