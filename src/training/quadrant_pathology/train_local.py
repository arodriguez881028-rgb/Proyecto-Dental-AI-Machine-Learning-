"""Offline 16-class quadrant/pathology fine-tuning from audited dental weights."""
from pathlib import Path
import os,sys,json,time,math,hashlib,argparse,statistics,copy
os.environ.update(PYTORCH_ENABLE_MPS_FALLBACK='1',YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',TQDM_DISABLE='1')
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from vision_worker import safe_checkpoint,digest
import torch
from ultralytics import settings
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
for k in ('sync','tensorboard','wandb','comet','clearml','mlflow','neptune','dvc','hub'):
 if k in settings:settings.update({k:False})

class OfflineTrainer(DetectionTrainer):
 def final_eval(self):
  # Only inspect/load the checkpoint produced by this run, using the restricted loader.
  if ARGS.benchmark:return
  if self.best.exists():
   ck=safe_checkpoint(self.best,digest(self.best));model=ck.get('ema') if ck.get('ema') is not None else ck['model']
   self.validator.args.plots=False
   self.metrics=self.validator(model=model.float())
   self.metrics.pop('fitness',None)


def sync():
 if ARGS.device=='mps':torch.mps.synchronize()


def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v) for v in x]
 if isinstance(x,torch.Tensor):return clean(x.detach().cpu().tolist())
 if isinstance(x,float) and not math.isfinite(x):return None
 return x


def main():
 torch.set_num_threads(2)
 if ARGS.device=='mps':
  if not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable')
  torch.mps.set_per_process_memory_fraction(.35)
 seed=json.loads((ROOT/'evaluation/vision/best_pathology_checkpoint.json').read_text());data=json.loads((OUT/'dataset_manifest.json').read_text());nc=len(data['classes'])
 start=time.perf_counter();ck=safe_checkpoint(seed['path'],seed['sha256']);old=(ck.get('ema') if ck.get('ema') is not None else ck['model']).float().eval()
 new=DetectionModel(cfg=copy.deepcopy(old.yaml),ch=3,nc=nc,verbose=False);new.names=dict(enumerate(data['classes']));new.load(old,verbose=False)
 # Preserve pathology features in the new output channels; four quadrant alternatives per pathology.
 with torch.no_grad():
  src=old.model[-1];dst=new.model[-1]
  for old_branch,new_branch in zip(src.cv3,dst.cv3):
   for q in range(4):
    for pathology in range(4):
     cid=q*4+pathology;new_branch[-1].weight[cid].copy_(old_branch[-1].weight[pathology]);new_branch[-1].bias[cid].copy_(old_branch[-1].bias[pathology]-math.log(4))
 del old,ck
 import gc;gc.collect()
 run_dir=OUT/'runs'/ARGS.name
 if run_dir.exists():raise RuntimeError('Run directory already exists; choose a fresh name')
 opts=dict(model=seed['path'],data=str(OUT/('benchmark_data.yaml' if ARGS.benchmark else 'data.yaml')),project=str(OUT/'runs'),name=ARGS.name,exist_ok=False,epochs=ARGS.epochs,patience=8,imgsz=640,batch=1,nbs=8,device=ARGS.device,workers=0,cache=False,amp=False,optimizer='AdamW',lr0=.0005,lrf=.1,weight_decay=.0005,warmup_epochs=1.,freeze=10,cos_lr=True,rect=True,multi_scale=0.,seed=271828,deterministic=True,pretrained=False,resume=False,save=True,save_period=-1,plots=False,verbose=False,val=True,fliplr=0.,flipud=0.,mosaic=0.,mixup=0.,copy_paste=0.,degrees=0.,translate=0.,scale=0.,shear=0.,perspective=0.,hsv_h=0.,hsv_s=0.,hsv_v=0.,close_mosaic=0,save_json=False)
 trainer=OfflineTrainer(overrides=opts);trainer.model=new
 profile={'device':ARGS.device,'source_checkpoint':seed['path'],'source_sha256':seed['sha256'],'classes':data['classes'],'batch_times':[],'epoch_history':[],'started_unix':time.time(),'benchmark':ARGS.benchmark,'train_N':32 if ARGS.benchmark else data['train_N'],'val_N':16 if ARGS.benchmark else data['val_N'],'max_epochs':ARGS.epochs,'completed':False,'independent_clinical_validation':False}
 def save():
  path=run_dir/'progress.json';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(clean(profile),indent=2))
 def epoch_start(t):profile['epoch_start']=time.perf_counter()
 def batch_start(t):sync();profile['batch_start']=time.perf_counter()
 def batch_end(t):
  sync();dt=time.perf_counter()-profile['batch_start'];profile['batch_times'].append(dt)
  if len(profile['batch_times'])%32==0:
   profile['elapsed_seconds']=time.perf_counter()-start;profile['current_epoch']=t.epoch+1;save();print('PROGRESS',json.dumps({'epoch':t.epoch+1,'batches_done':len(profile['batch_times']),'last_batch_s':round(dt,3)}),flush=True)
 def fit_end(t):
  sync();row={'epoch':t.epoch+1,'seconds':time.perf_counter()-profile['epoch_start'],'metrics':clean(t.metrics)};profile['epoch_history'].append(row);profile['elapsed_seconds']=time.perf_counter()-start;save();print('EPOCH',json.dumps(clean(row)),flush=True)
 trainer.add_callback('on_train_epoch_start',epoch_start);trainer.add_callback('on_train_batch_start',batch_start);trainer.add_callback('on_train_batch_end',batch_end);trainer.add_callback('on_fit_epoch_end',fit_end)
 save()
 try:
  trainer.train();profile['completed']=True;profile['completed_epochs']=trainer.epoch+1;profile['elapsed_seconds']=time.perf_counter()-start
  times=profile['batch_times'][8:] or profile['batch_times'];profile['steady_batch_median_seconds']=statistics.median(times);profile['steady_batch_mean_seconds']=statistics.mean(times)
  profile['checkpoints']={p.name:{'path':str(p),'sha256':digest(p)} for p in (run_dir/'weights').glob('*.pt')};save();print('COMPLETED',json.dumps({'elapsed_seconds':profile['elapsed_seconds'],'steady_batch_mean_seconds':profile['steady_batch_mean_seconds']}),flush=True)
 except Exception as e:
  profile['error']=type(e).__name__+': '+str(e)[:800];profile['elapsed_seconds']=time.perf_counter()-start;save();raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--benchmark',action='store_true');ap.add_argument('--device',choices=['mps','cpu'],default='mps');ap.add_argument('--epochs',type=int,default=30);ap.add_argument('--name',required=True);ARGS=ap.parse_args();main()
