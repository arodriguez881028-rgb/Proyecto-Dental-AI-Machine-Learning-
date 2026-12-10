"""Offline sequential FDI/joint-checkpoint inference. Uses audited safe loader."""
from pathlib import Path
import json,sys,io,contextlib,base64,time,gc,hashlib,zipfile
from vision_worker import ROOT,safe_checkpoint

def run(req):
 import torch,numpy as np,resource
 from PIL import Image,ImageOps
 from ultralytics.models.yolo.detect import DetectionPredictor
 model_id=req['model_id'];registry=json.loads((ROOT/'evaluation/vision/all_checkpoint_registry.json').read_text())
 m=next(r for r in registry if r['model_id']==model_id and r['group'] in ('FDI_32','FDI_patologia_97','patologia_4','morfologia_4'))
 if model_id!='01_modelo2_patologia__best':raise ValueError('This check is restricted to the original Nano')
 m['input_size']=640
 torch.set_num_threads(2);t=time.perf_counter();ck=safe_checkpoint(m['path'],m['sha256']);model=(ck.get('ema') if ck.get('ema') is not None else ck['model']).float().eval();model.args=ck.get('train_args',{});model.pt_path=m['path']
 if {str(k):str(v) for k,v in model.names.items()}!=m['classes']:raise ValueError('Class map changed')
 load=time.perf_counter()-t
 conf=float(req.get('confidence',.001))
 if not .001<=conf<=.95:raise ValueError('Invalid confidence')
 pred=DetectionPredictor(overrides={'imgsz':m['input_size'],'conf':conf,'iou':.7,'max_det':300,'device':'cpu','batch':1,'rect':True,'save':False,'save_txt':False,'save_crop':False,'show':False,'verbose':False,'augment':False,'half':False,'project':str(ROOT/'.runtime/location_predict'),'name':'volatile','exist_ok':True});pred.setup_model(model=model,verbose=False)
 jobs=req.get('cases')
 if jobs is None:jobs=[{'image_id':'upload','image_base64':req['image_base64']}]
 if not 1<=len(jobs)<=50:raise ValueError('Batch limit')
 output=[]
 z=zipfile.ZipFile(req['archive_path']) if req.get('archive_path') else None
 try:
  for job in jobs:
   raw=z.read(job['member']) if z else base64.b64decode(job['image_base64'],validate=True)
   if 'sha256' in job and hashlib.sha256(raw).hexdigest()!=job['sha256']:raise ValueError('Input changed')
   if len(raw)>10*1024*1024:raise ValueError('Image too large')
   with Image.open(io.BytesIO(raw)) as im:
    if im.format not in ('PNG','JPEG') or im.width*im.height>16_000_000:raise ValueError('Invalid image')
    im.load();image=ImageOps.exif_transpose(im).convert('RGB')
   t=time.perf_counter();result=pred(source=np.array(image)[:,:,::-1].copy(),stream=False)[0];seconds=time.perf_counter()-t
   boxes=[]
   if result.boxes is not None:
    for b in result.boxes:
     cid=int(b.cls.item());boxes.append({'class_id':cid,'class_name':m['classes'][str(cid)],'score':float(b.conf.item()),'xyxy':[float(v) for v in b.xyxy[0].tolist()]})
   output.append({'image_id':job['image_id'],'image_size':list(image.size),'detections':boxes,'latency_seconds':seconds})
   del result,image;gc.collect()
 finally:
  if z:z.close()
 return {'status':'ok','model_id':model_id,'model_sha256':m['sha256'],'classes':m['classes'],'input_size':m['input_size'],'cases':output,'performance':{'model_load_seconds':load,'peak_RSS_worker_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'device':'cpu'},'image_saved':False}
if __name__=='__main__':
 try:
  req=json.loads(sys.stdin.read())
  with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):answer=run(req)
  print(json.dumps(answer,ensure_ascii=False,allow_nan=False))
 except Exception as e:print(json.dumps({'status':'error','message':str(e)[:400]}));sys.exit(1)
