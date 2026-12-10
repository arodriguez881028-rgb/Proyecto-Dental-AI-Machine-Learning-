"""Additional task-specific evaluation, no reexecution of past pathology experiments."""
from pathlib import Path
import sys,json,hashlib,zipfile,subprocess,csv
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT))
from evaluate_exploratory import summarize

def main():
 models=json.loads((OUT/'models_comparison.json').read_text());archive=Path.home()/'Downloads/training_data.zip'
 policy={'primary':'FDI mAP50:95 on 20 fixed public enumeration training images','sample':'20 first images sorted SHA256(file_name), not tuned','scope':'public training potentially seen; no independent quality claim','secondary':['per-quadrant recall','CPU memory','latency'],'joint_model':'20 joint FDI/pathology checkpoint on the existing frozen 50 diagnosis images; reported separately'}
 (OUT/'location_selection_criteria.json').write_text(json.dumps(policy,indent=2))
 with zipfile.ZipFile(archive) as z:
  ann_member='training_data/quadrant_enumeration/train_quadrant_enumeration.json';raw=z.read(ann_member);data=json.loads(raw);qmap={c['id']:str(c['name']) for c in data['categories_1']};emap={c['id']:str(c['name']) for c in data['categories_2']}
  selected=sorted(data['images'],key=lambda x:hashlib.sha256(x['file_name'].encode()).hexdigest())[:20];jobs=[]
  members={Path(n).name:n for n in z.namelist() if n.startswith('training_data/quadrant_enumeration/') and n.endswith('.png')}
  # Reference classes come from real FDI checkpoint, annotation IDs decoded via names.
  fdi=next(m for m in models if m['group']=='FDI_32');classmap={v:int(k) for k,v in fdi['classes'].items()}
  for im in selected:
   member=members[im['file_name']];content=z.read(member);gt=[]
   for a in data['annotations']:
    if a['image_id']!=im['id']:continue
    x,y,w,h=a['bbox'];tooth=qmap[a['category_id_1']]+emap[a['category_id_2']]
    gt.append({'class_id':classmap[tooth],'xyxy':[x,y,x+w,y+h]})
   jobs.append({'image_id':im['id'],'member':member,'sha256':hashlib.sha256(content).hexdigest(),'ground_truth':gt})
  (OUT/'location_dataset_manifest.json').write_text(json.dumps({'annotation_member':ann_member,'annotation_sha256':hashlib.sha256(raw).hexdigest(),'cases':jobs,'independent':False},indent=2))
 worker=ROOT/'vision_location_worker.py';rows=[]
 for m in [m for m in models if m['group'] in ('FDI_32','FDI_patologia_97')]:
  current=jobs if m['group']=='FDI_32' else json.loads((OUT/'exploratory_dataset_manifest.json').read_text())['cases']
  request={'model_id':m['model_id'],'archive_path':str(archive),'cases':current,'confidence':.001}
  key=hashlib.sha256(json.dumps(request,sort_keys=True).encode()+worker.read_bytes()).hexdigest();dest=OUT/'location_predictions'/f"{m['model_id']}_{key[:12]}.json"
  if dest.exists():pred=json.loads(dest.read_text())
  else:
   print('Sequential CPU:',m['model_id'],len(current),'images',flush=True)
   p=subprocess.run([str(ROOT/'.runtime/vision_env/bin/python'),str(worker)],input=json.dumps(request),text=True,capture_output=True,timeout=600)
   pred=json.loads(p.stdout)
   if p.returncode or pred['status']!='ok':raise RuntimeError(pred)
   dest.write_text(json.dumps(pred,indent=2))
  if m['group']=='FDI_32':
   cases=[{**a,'ground_truth':b['ground_truth']} for a,b in zip(pred['cases'],current)];metric=summarize(cases,m['classes']);row={'model_id':m['model_id'],'prediction_cache':dest.name,'metrics':metric,'performance':pred['performance']};rows.append(row)
   print(m['model_id'],'AP95=',metric['aggregate']['mAP50_95'],flush=True)
  else:
   path_ids={'impacted':0,'caries':1,'periapical_lesion':2,'deep_caries':3};cases=[]
   for a,b in zip(pred['cases'],current):
    ds=[{**d,'class_id':path_ids[d['class_name'].split('_',1)[1]]} for d in a['detections']]
    cases.append({**a,'detections':ds,'ground_truth':b['ground_truth']})
   metric=summarize(cases,{'0':'Impacted','1':'Caries','2':'Periapical_Lesion','3':'Deep_Caries'})
   row={'model_id':m['model_id'],'prediction_cache':dest.name,'pathology_collapsed_metrics':metric,'performance':pred['performance'],'not_same_task_as_FDI32':True};(OUT/'joint_model_evaluation.json').write_text(json.dumps(row,indent=2));print('Joint collapsed pathology AP95=',metric['aggregate']['mAP50_95'],flush=True)
 (OUT/'location_model_comparison.json').write_text(json.dumps({'models':rows,'independent':False,'selection_scope':'provisional, based on fixed public training sample only'},indent=2))
 best=max(rows,key=lambda x:x['metrics']['aggregate']['mAP50_95']);m=next(m for m in models if m['model_id']==best['model_id']);m.update(selection_status='provisional_FDI_localizer_public_training20',selection_reason='Highest observed FDI mAP50:95 on fixed20 public training images, not independent validation',evaluation_file='location_model_comparison.json');(OUT/'selected_location_model.json').write_text(json.dumps(m,indent=2))
 print('Selected provisional FDI localizer:',m['model_id'],flush=True)
if __name__=='__main__':main()
