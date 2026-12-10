"""Paquete real para revisión especializada; no asigna verificación humana."""
import argparse,csv,copy,hashlib,json
from pathlib import Path
from grounded_answers import passage_fingerprint,component_plan_digest
from semantic_sufficiency import question_digest,evidence_digest
ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=ROOT/'data/review_packets/clinical_v1');args=parser.parse_args()
    if args.output_dir.exists():raise FileExistsError('Usa un directorio nuevo')
    corpus=json.loads((ROOT/'data/corpus_evaluation_v2.json').read_text());challenge=json.loads((ROOT/'data/challenge_dataset_v1_provisional.json').read_text())['cases'];by_id={c['id']:c for c in challenge}
    specs=[
        ('C123',None,['Determinantes del pronóstico inicial de avulsión permanente','Condiciones y límites de lo descrito por la guía']),
        ('C132',None,['Características de la férula descritas','Contexto de dientes permanentes reimplantados y excepciones']),
        ('C100',None,['Seguimiento de terceros molares incluidos bajo vigilancia','Periodicidad, condiciones y límites de la recomendación']),
        ('C102',None,['Indicación o ausencia de indicación de tomografía de rutina','Condiciones, excepciones y grado de evidencia']),
        ('EN01','147f764b3d8681ae06b095218c7e5524d8ae36d4f6fbeb0f8516d08387cde4c9',['Población, dentición, síntomas y contexto de caries profunda','Qué comparación de técnicas plantea el apartado; no extrapolar una recomendación truncada']),
        ('EN02','80be9f9612a006f345cefa39257ea9d5de91b39332c547599fd608ffd61636f7',['Contexto y condiciones de aplicación de protectores cavitarios','Recomendación, negaciones, incertidumbre y necesidad de revisar tabla original'])]
    packets=[];registry={'schema_version':1,'passage_reviews':{},'question_reviews':{},'claim_reviews':{}}
    for id,chunk_id,descriptions in specs:
        if chunk_id:
            p=copy.deepcopy(next(p for p in corpus if p['chunk_id']==chunk_id))
            q=('¿Qué comparación de técnicas de eliminación de caries plantea la guía para dientes permanentes y con qué condiciones?' if id=='EN01' else '¿Qué indica la guía sobre aplicar de rutina un protector cavitario en caries profunda de dientes permanentes y qué límites reconoce?')
        else:p=copy.deepcopy(by_id[id]['passage']);q=by_id[id]['question']
        p['ref']='F1';components=[{'id':f'C{i+1}','description':description} for i,description in enumerate(descriptions)]
        pdf=ROOT/'data/protocolos'/p['source'];pdf_sha=hashlib.sha256(pdf.read_bytes()).hexdigest()
        registry['passage_reviews'][p['chunk_id']]={'human_verified':False,'reviewer':None,'reviewed_at':None,'rationale':None,
            'passage_sha256':passage_fingerprint(p),'pdf_sha256':pdf_sha,'review_scope':'full_chunk_with_context','context_compatible':None,'table_verified':False}
        registry['question_reviews'][question_digest(q)]={'human_verified':False,'reviewer':None,'reviewed_at':None,'rationale':None,
            'components':components,'evidence_chunk_ids':[p['chunk_id']],'component_plan_sha256':component_plan_digest(components),'question_sha256':question_digest(q),
            'evidence_sha256':evidence_digest([p]),'status':'unknown'}
        packets.append({'id':id,'question':q,'components':components,'passages':[p],'pdf_sha256':pdf_sha,
            'human_verified':False,'translation_es':None,'review_required':['Inspeccionar página completa y contexto contiguo.','Comprobar condiciones, excepciones y negaciones.','Revisar integridad de tablas si corresponde.','Adjudicar compatibilidad y suficiencia por componente.','Si el original está en inglés, revisar la traducción ES y su alineación.']})
    args.output_dir.mkdir(parents=True)
    with (args.output_dir/'packet.json').open('x') as f:json.dump({'status':'pending_specialist_review_not_gold','cases':packets,
        'original_data_unchanged':True,'holdout_used':False,'generation_allowed':False},f,ensure_ascii=False,indent=2)
    with (args.output_dir/'review_store_draft.json').open('x') as f:json.dump(registry,f,ensure_ascii=False,indent=2)
    with (args.output_dir/'adjudication.csv').open('x',newline='') as f:
        fields=['case_id','question','source','page','component_id','component_description','supported','supporting_quote','translation_es','clinical_reviewer','reviewed_at','rationale'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for c in packets:
            for comp in c['components']:writer.writerow({'case_id':c['id'],'question':c['question'],'source':c['passages'][0]['source'],'page':c['passages'][0]['page'],'component_id':comp['id'],'component_description':comp['description']})
    print(f'{len(packets)} casos para revisión; cero aprobaciones. {args.output_dir}')


if __name__=='__main__':main()
