"""Registro local de revisión. No altera PDFs, índices ni etiquetas históricas."""
import copy
import hashlib
import json
from pathlib import Path
from grounded_answers import passage_fingerprint,component_plan_digest
from semantic_sufficiency import question_digest,evidence_digest


class ReviewStore:
    def __init__(self,path,pdf_dir):
        self.path=Path(path);self.pdf_dir=Path(pdf_dir).resolve()
        self.data=json.loads(self.path.read_text())
        if self.data.get('schema_version')!=1:raise ValueError('Versión de registro no soportada')
        for key in ('passage_reviews','question_reviews','claim_reviews'):
            if not isinstance(self.data.get(key),dict) or not all(isinstance(v,dict) for v in self.data[key].values()):raise ValueError('Registro de revisión incompleto')

    def prepare(self,question,passages,components):
        prepared=[];reviews={};issues=[]
        question_record=self.data['question_reviews'].get(question_digest(question),{})
        selected_ids=question_record.get('evidence_chunk_ids')
        if selected_ids is not None:
            by_id={p.get('chunk_id'):p for p in passages}
            if (not isinstance(selected_ids,list) or not selected_ids or
                not all(isinstance(id,str) for id in selected_ids) or
                len(set(selected_ids))!=len(selected_ids) or any(id not in by_id for id in selected_ids)):
                return {'passages':[],'reviews':{},'adjudication':None,'claim_reviews':{},
                        'issues':[{'reason':'Faltan evidencias revisadas en los fragmentos recuperados'}]}
            passages=[copy.deepcopy(by_id[id]) for id in selected_ids]
            for i,p in enumerate(passages,1):p['ref']=f'F{i}'
        for original in passages:
            p=copy.deepcopy(original);record=self.data['passage_reviews'].get(p.get('chunk_id'),{})
            identity=passage_fingerprint(p);source=p.get('source','');file=(self.pdf_dir/source).resolve()
            safe=bool(source and Path(source).name==source and file.is_relative_to(self.pdf_dir) and file.is_file())
            source_hash=hashlib.sha256(file.read_bytes()).hexdigest() if safe else None
            valid=bool(safe and record.get('human_verified') is True and record.get('reviewer') and record.get('reviewed_at')
                and record.get('passage_sha256')==identity and record.get('pdf_sha256')==source_hash
                and record.get('context_compatible') is True and record.get('table_verified') is True
                and record.get('rationale') and record.get('review_scope')=='full_chunk_with_context')
            # Una revisión no puede anular automáticamente una exclusión clínica.
            if valid and p.get('evidence_validation',{}).get('status')!='excluded':
                v=p.setdefault('evidence_validation',{})
                # El revisor asume explícitamente el contexto y la integridad del
                # fragmento; la copia mantiene todas las advertencias originales.
                v['original_status']=v.get('status');v['status']='candidate';v['human_review_id']=identity
                reviews[p['chunk_id']]={**record,'evidence_sha256':evidence_digest([p])}
            else:issues.append({'chunk_id':p.get('chunk_id'),'reason':'Revisión ausente, obsoleta o evidencia excluida'})
            prepared.append(p)
        adjudication=self.data['question_reviews'].get(question_digest(question))
        if adjudication and (adjudication.get('evidence_sha256')!=evidence_digest(prepared) or
                             adjudication.get('component_plan_sha256')!=component_plan_digest(components)):
            adjudication=None;issues.append({'reason':'Adjudicación de pregunta obsoleta'})
        return {'passages':prepared,'reviews':reviews,'adjudication':adjudication,
                'claim_reviews':self.data['claim_reviews'],'issues':issues}

    def components_for(self,question):
        review=self.data['question_reviews'].get(question_digest(question),{})
        return copy.deepcopy(review.get('components',[]))
