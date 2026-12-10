"""Evaluate saved new weights and original pathology baseline on the same141 val images.
No test set, augmentation, patient identifiers, or clinical conclusions are invented.
"""
from pathlib import Path
import sys,json,hashlib,subprocess,zipfile,collections
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'evaluation/vision'))
from evaluate_exploratory import summarize,iou

def run():
 profile=json.loads((OUT/'runs/quad16_mps_full_01/progress.json').read_text());assert profile['completed'] and not profile.get('error')
 dataset=json.loads((OUT/'dataset_manifest.json').read_text());seed=json.loads((ROOT/'evaluation/vision/best_pathology_checkpoint.json').read_text());best=OUT/'runs/quad16_mps_full_01/weights/best.pt'
 # Reuse the same restricted loader in an isolated metadata process (framework not imported in frontend).
 p=subprocess.run([str(ROOT/'.runtime/vision_env/bin/python'),str(ROOT/'vision_worker.py')],input=json.dumps({'operation':'inspect','path':str(best),'sha256':hashlib.sha256(best.read_bytes()).hexdigest()}),text=True,capture_output=True,timeout=120)
 actual=json.loads(p.stdout)
 if p.returncode or actual.get('status')=='error':raise RuntimeError(actual)
 expected=dict((str(i),n) for i,n in enumerate(dataset['classes']));assert actual['classes']==expected
 metadata={'model_id':'quad16_yolov8s_finetuned','path':str(best),'sha256':actual['sha256'],'group':'quadrant_pathology_16','class_count':16,'classes':expected,'input_size':640,'size_MiB':best.stat().st_size/2**20,'architecture_name':'YOLOv8s · Q1–Q4','framework':'Ultralytics/PyTorch','modality':'Panorámicas completas; cuatro patologías y cuatro cuadrantes predichos directamente, sin FDI','preprocessing':'Letterbox rect=True, RGB float32/255, input640, sin augmentation en inferencia','selection_status':'experimental_finetuned_quadrant_pathology','registry':'direct_quadrant','ready_for_experimental_demo':False,'clinical_validation':False,'source_checkpoint_sha256':seed['sha256'],'best_epoch':actual['checkpoint_epoch']+1,'completed_epochs':profile['completed_epochs'],'official_checkpoint_metrics':actual['checkpoint_metrics'],'validation_images':141,'original_pretraining_exposure_unknown':True}
 (OUT/'trained_model.json').write_text(json.dumps(metadata,indent=2))
 archive=Path.home()/'Downloads/training_data.zip'
 with zipfile.ZipFile(archive) as z:data=json.loads(z.read('training_data/quadrant-enumeration-disease/train_quadrant_enumeration_disease.json'))
 qmap={r['id']:int(r['name']) for r in data['categories_1']};pnames={'Impacted':0,'Caries':1,'Periapical_Lesion':2,'Deep_Caries':3};pmap={r['id']:pnames[r['name'].replace(' ','_')] for r in data['categories_3']};anns=collections.defaultdict(list)
 for a in data['annotations']:anns[a['image_id']].append(a)
 jobs=[]
 for row in dataset['samples']:
  if row['split']!='val':continue
  gt=[]
  for a in anns[row['image_id']]:
   x,y,w,h=a['bbox'];cid=(qmap[a['category_id_1']]-1)*4+pmap[a['category_id_3']];gt.append({'class_id':cid,'xyxy':[x,y,x+w,y+h]})
  jobs.append({'image_id':row['image_id'],'member':row['source_member'],'sha256':row['source_sha256'],'ground_truth':gt})
 (OUT/'validation_manifest.json').write_text(json.dumps({'jobs':jobs,'source':'public training, freshly held out from fine-tuning, possible earlier exposure'},indent=2))
 outputs={}
 for mode,model_id,worker in [('direct',metadata['model_id'],'vision_direct_quadrant_worker.py'),('baseline',seed['model_id'],'vision_all_models_worker.py')]:
  cases=[]
  for start in range(0,len(jobs),50):
   batch=jobs[start:start+50];cache_key=hashlib.sha256(json.dumps(batch,sort_keys=True).encode()+((metadata['sha256'] if mode=='direct' else seed['sha256']).encode())).hexdigest()[:12];cache=OUT/f'validation_{mode}_{start:03d}_{cache_key}.json'
   if cache.exists():pred=json.loads(cache.read_text())
   else:
    req={'model_id':model_id,'archive_path':str(archive),'cases':batch,'confidence':.001}
    p=subprocess.run([str(ROOT/'.runtime/vision_env/bin/python'),str(ROOT/worker)],input=json.dumps(req),text=True,capture_output=True,timeout=600)
    pred=json.loads(p.stdout)
    if p.returncode or pred.get('status')!='ok':raise RuntimeError(pred)
    cache.write_text(json.dumps(pred,indent=2))
   for a,b in zip(pred['cases'],batch):assert a['image_id']==b['image_id'];cases.append({**a,'ground_truth':b['ground_truth']})
   print('Validation',mode,len(cases),'/',len(jobs),flush=True)
  outputs[mode]=cases
 joint=summarize(outputs['direct'],expected)
 collapse=lambda case:{**case,'detections':[{**d,'class_id':d['class_id']%4} for d in case['detections']],'ground_truth':[{**g,'class_id':g['class_id']%4} for g in case['ground_truth']]}
 pathnames={str(i):p for p,i in pnames.items()};path=summarize([collapse(c) for c in outputs['direct']],pathnames)
 baseline=summarize([{**c,'ground_truth':[{**g,'class_id':g['class_id']%4} for g in c['ground_truth']]} for c in outputs['baseline']],pathnames)
 # Quadrant correctness conditional on an IoU/pathology match; report denominator explicitly.
 matched=correct=0
 for c in outputs['direct']:
  ps=sorted([d for d in c['detections'] if d['score']>=.25],key=lambda d:d['score'],reverse=True);gs=c['ground_truth'];matrix=iou([d['xyxy'] for d in ps],[g['xyxy'] for g in gs]);used=set()
  for k,d in enumerate(ps):
   options=[(matrix[k,j],j) for j,g in enumerate(gs) if j not in used and g['class_id']%4==d['class_id']%4 and matrix[k,j]>=.5]
   if options:
    v,j=max(options);used.add(j);matched+=1;correct+=d['class_id']//4==gs[j]['class_id']//4
 conditional={'correct':correct,'matched_pathology_boxes':matched,'fraction':correct/matched if matched else None,'not_overall_accuracy':True,'excluded_unmatched_and_missed_objects':True}
 metrics={'joint_16':joint,'pathology_collapsed_4':path,'baseline_pathology_4':baseline,'quadrant_conditional':conditional,'N_val_images':141,'GT_objects':sum(len(j['ground_truth']) for j in jobs),'independent':False,'possible_pretraining_exposure':True,'clinical_validation':False,'reference':'DENTEX public training human annotations; no human review of predictions'}
 (OUT/'validation_metrics.json').write_text(json.dumps(metrics,indent=2))
 # Available for transparent experimental review; never marked clinically valid.
 metadata['ready_for_experimental_demo']=True;metadata['evaluation_file']=str(OUT/'validation_metrics.json');metadata['demo_quality_checks']={'joint_precision_ge_0_70':joint['aggregate']['precision']>=.70,'joint_recall_ge_0_70':joint['aggregate']['recall']>=.70,'conditional_quadrant_ge_0_90':bool(conditional['fraction'] and conditional['fraction']>=.90)};metadata['demo_quality_checks_all_pass']=all(metadata['demo_quality_checks'].values());(OUT/'trained_model.json').write_text(json.dumps(metadata,indent=2))
 print('JOINT',joint['aggregate']);print('PATH',path['aggregate']);print('BASELINE',baseline['aggregate']);print('QUADRANT conditional',conditional)
if __name__=='__main__':run()
