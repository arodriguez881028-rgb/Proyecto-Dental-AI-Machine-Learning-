"""Evaluate every distinct locally trained best/last; reuse completed inference exactly.
Task references remain separate. No rerun of archived generative experiments.
"""
from pathlib import Path
import sys,json,hashlib,subprocess,zipfile,csv
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT))
from evaluate_exploratory import summarize

def run():
 models=json.loads((OUT/'all_checkpoint_registry.json').read_text());path_manifest=json.loads((OUT/'exploratory_dataset_manifest.json').read_text());enum_manifest=json.loads((OUT/'location_dataset_manifest.json').read_text());archive=path_manifest['archive_path'];cache=OUT/'all_checkpoint_predictions';cache.mkdir(exist_ok=True)
 policy={'scope':'all36 distinct dental best/last checkpoints, original input per checkpoint','primary_by_task':'mAP50:95 on fixed task-specific public training sample','samples':{'pathology':'existing50 diagnosis images','FDI':'existing20 enumeration images','morphology':'same20 enumeration images with FDI tooth positions mapped to morphology'},'independent':False,'original_checkpoints_untouched':True,'no_new_threshold_tuning':True,'base_COCO_and_general_Keras_excluded_as_unrelated':True}
 (OUT/'all_checkpoint_evaluation_criteria.json').write_text(json.dumps(policy,indent=2))
 with zipfile.ZipFile(archive) as z:data=json.loads(z.read(path_manifest['annotations_member']))
 qmap={c['id']:str(c['name']) for c in data['categories_1']};emap={c['id']:str(c['name']) for c in data['categories_2']};pmap={c['id']:c['name'].lower().replace(' ','_') for c in data['categories_3']}
 byimage={i['id']:[] for i in data['images']}
 for a in data['annotations']:byimage[a['image_id']].append(a)
 existing_path=json.loads((OUT/'exploratory_metrics.json').read_text())['models'];existing_fdi=json.loads((OUT/'location_model_comparison.json').read_text())['models'];joint=json.loads((OUT/'joint_model_evaluation.json').read_text());registry_best=json.loads((OUT/'models_comparison.json').read_text());besthash={m['model_id']:m['sha256'] for m in registry_best}
 reused={}
 for x in existing_path:reused[(x['model_sha256'],x['input_size'])]=(OUT/'predictions'/x['prediction_cache'])
 for x in existing_fdi:reused[(besthash[x['model_id']],640)]=OUT/'location_predictions'/x['prediction_cache']
 reused[(besthash[joint['model_id']],1024)]=OUT/'location_predictions'/joint['prediction_cache']
 rows=[]
 for m in models:
  group=m['group'];jobs=path_manifest['cases'] if group in ('patologia_4','FDI_patologia_97') else enum_manifest['cases']
  req={'model_id':m['model_id'],'archive_path':archive,'cases':jobs,'confidence':.001}
  key=hashlib.sha256(json.dumps(req,sort_keys=True).encode()+m['sha256'].encode()+(ROOT/'vision_all_models_worker.py').read_bytes()).hexdigest()
  dest=cache/(m['model_id']+'_'+key[:12]+'.json');source=reused.get((m['sha256'],m['input_size']))
  if dest.exists():source=dest
  if source:
   pred=json.loads(source.read_text());print('Reuse',m['model_id'],flush=True)
  else:
   print('Sequential CPU',m['model_id'],'input',m['input_size'],'N',len(jobs),flush=True)
   p=subprocess.run([str(ROOT/'.runtime/vision_env/bin/python'),str(ROOT/'vision_all_models_worker.py')],input=json.dumps(req),text=True,capture_output=True,timeout=600)
   pred=json.loads(p.stdout)
   if p.returncode or pred.get('status')!='ok':raise RuntimeError(pred)
   dest.write_text(json.dumps(pred,indent=2));source=dest
  cases=[];outside_vocab=0
  for a,b in zip(pred['cases'],jobs):
   assert a['image_id']==b['image_id']
   ps=a['detections'];gt=b['ground_truth']
   if group=='morfologia_4':
    fdinames=next(x for x in models if x['group']=='FDI_32')['classes'];gt=[{**g,'class_id':0 if int(fdinames[str(g['class_id'])][-1])<=2 else 1 if int(fdinames[str(g['class_id'])][-1])==3 else 2 if int(fdinames[str(g['class_id'])][-1])<=5 else 3} for g in gt]
   if group=='FDI_patologia_97':
    path_ids={'impacted':0,'caries':1,'periapical_lesion':2,'deep_caries':3};ps=[{**d,'class_id':path_ids[m['classes'][str(d['class_id'])].split('_',1)[1]]} for d in ps]
   cases.append({**a,'detections':ps,'ground_truth':gt})
  names=m['classes'] if group!='FDI_patologia_97' else {'0':'Impacted','1':'Caries','2':'Periapical_Lesion','3':'Deep_Caries'}
  metric=summarize(cases,names);row={'model_id':m['model_id'],'sha256':m['sha256'],'group':group,'input_size':m['input_size'],'prediction_cache':str(source.relative_to(ROOT)),'aggregate':metric['aggregate'],'per_class':metric['per_class'],'independent':False,'historical_metrics':m['original_checkpoint_metrics']}
  if group=='FDI_patologia_97':row['metric_scope']='pathology4 collapsed from joint classes, not FDI97 quality'
  if 'performance' in pred:row['performance']=pred['performance']
  rows.append(row)
  (OUT/'all_checkpoint_comparison.json').write_text(json.dumps({'models':rows,'complete':len(rows)==len(models),'independent':False},indent=2))
  print('Result',m['model_id'],'mAP95',round(metric['aggregate']['mAP50_95'],4),flush=True)
 flat=[{'model_id':r['model_id'],'group':r['group'],'input_size':r['input_size'],**r['aggregate'],'scope':r.get('metric_scope','task_specific_public_training')} for r in rows]
 with (OUT/'all_checkpoint_comparison.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
 print('All distinct dental checkpoints evaluated:',len(rows),flush=True)
if __name__=='__main__':run()
