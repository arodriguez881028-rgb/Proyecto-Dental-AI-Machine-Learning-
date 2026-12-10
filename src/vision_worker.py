"""Isolated offline Vision worker. Image bytes stay in stdin/stdout, never written."""
from pathlib import Path
import os, sys, json, hashlib, zipfile, pickletools, importlib, io, contextlib, time, gc, base64, socket
ROOT=Path(__file__).resolve().parent
os.environ.update(YOLO_CONFIG_DIR=str(ROOT/'.runtime/vision_settings'),YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')

def deny_network(event,args):
    if event=='socket.connect':raise RuntimeError('Vision offline: conexión de red bloqueada')
sys.addaudithook(deny_network)

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def safe_checkpoint(path,expected_hash,device='cpu'):
    import torch
    if digest(path)!=expected_hash:raise ValueError('Los pesos no coinciden con el inventario verificado')
    with zipfile.ZipFile(path) as z:
        raw=z.read(next(n for n in z.namelist() if n.endswith('data.pkl')))
    names=sorted({a.replace(' ','.') for o,a,_ in pickletools.genops(raw) if o.name=='GLOBAL'})
    allowed=[]
    specific={'collections.OrderedDict','__builtin__.set','builtins.set','_codecs.encode',
              'ultralytics.utils.IterableSimpleNamespace','ultralytics.utils.loss.BboxLoss','ultralytics.utils.loss.DFLoss','ultralytics.utils.loss.v8DetectionLoss','ultralytics.utils.tal.TaskAlignedAssigner'}
    for name in names:
        if not (name.startswith(('torch.nn.modules.','ultralytics.nn.modules.')) or name in specific or name in {'ultralytics.nn.tasks.DetectionModel','torch.FloatStorage','torch.HalfStorage','torch.LongStorage','torch.Size','torch.device','numpy._core.multiarray.scalar','numpy.dtype','torch._utils._rebuild_parameter','torch._utils._rebuild_tensor_v2'}):
            raise ValueError('Global de checkpoint no admitido: '+name)
        mod,attr=name.rsplit('.',1)
        obj=set if name=='__builtin__.set' else getattr(importlib.import_module(mod),attr)
        allowed.append((obj,name))
    import numpy as np
    allowed.extend([np.dtypes.Float64DType,np.dtypes.Float32DType,np.dtypes.Int64DType,np.dtypes.Int32DType,np.dtypes.BoolDType])
    with torch.serialization.safe_globals(allowed):
        return torch.load(path,map_location=device,weights_only=True)

def metadata(path,expected_hash):
    import torch
    ck=safe_checkpoint(path,expected_hash)
    m=ck.get('ema') if ck.get('ema') is not None else ck.get('model')
    names={str(k):str(v) for k,v in m.names.items()}
    args=ck.get('train_args',{})
    result={'path':str(path),'sha256':expected_hash,'classes':names,'class_count':len(names),'task':args.get('task','detect'),'architecture':args.get('model'),
      'architecture_yaml':getattr(m,'yaml',{}).get('yaml_file'),'input_size':args.get('imgsz'), 'training_dataset_path':args.get('data'),'checkpoint_epoch':ck.get('epoch'),
      'checkpoint_metrics':ck.get('train_metrics',{}),'original_framework_version':ck.get('version'),
      'parameters':sum(p.numel() for p in m.parameters()),'preprocessing':'Ultralytics letterbox, RGB, float32 /255; no random augmentation',
      'normalization':'0..1; no mean/std additional','modality':'panorámica, según documentación de entrenamiento; no generalizar a periapical/bitewing',
      'safe_load':'torch.load(weights_only=True), audited exact globals and SHA-256; CPU; original weights unchanged',
      'dataset_available':False,'patient_split_auditable':False}
    del m,ck;gc.collect()
    return result

def predict(payload):
    import torch, numpy as np, psutil
    from PIL import Image,ImageOps,ImageDraw
    from ultralytics.models.yolo.detect import DetectionPredictor
    manifest=json.loads((ROOT/'evaluation/vision/selected_model.json').read_text())
    t=time.perf_counter();ck=safe_checkpoint(Path(manifest['path']),manifest['sha256']);model=(ck.get('ema') if ck.get('ema') is not None else ck['model']).float().eval()
    model.args=ck.get('train_args',{});model.pt_path=manifest['path'];
    if {str(k):str(v) for k,v in model.names.items()}!=manifest['classes']:raise ValueError('Mapa de clases distinto del registro seleccionado')
    load_s=time.perf_counter()-t
    torch.set_num_threads(2)
    raw=base64.b64decode(payload['image_base64'],validate=True)
    if len(raw)>10*1024*1024:raise ValueError('La imagen supera 10 MB')
    with Image.open(io.BytesIO(raw)) as im:
        if im.width*im.height>16_000_000:raise ValueError('La imagen supera 16 megapíxeles')
        if im.format not in ('JPEG','PNG'):raise ValueError('Solo PNG/JPEG')
        im.load();image=ImageOps.exif_transpose(im).convert('RGB')
    device=payload.get('device','cpu')
    if device not in ['cpu','mps']:raise ValueError('Dispositivo no admitido')
    if device=='mps' and not torch.backends.mps.is_available():device='cpu'
    conf=float(payload.get('confidence',.25))
    if not .01<=conf<=.95:raise ValueError('Umbral fuera de rango')
    kwargs={'imgsz':manifest['input_size'],'conf':conf,'iou':.7,'device':device,'batch':1,'rect':True,'save':False,'save_txt':False,'save_crop':False,'show':False,'verbose':False,'augment':False,'half':False,'project':str(ROOT/'.runtime/vision_predict'),'name':'volatile','exist_ok':True}
    fallback=False
    def forward(dev):
        pred=DetectionPredictor(overrides={**kwargs,'device':dev});pred.setup_model(model=model,verbose=False)
        if dev=='mps':torch.mps.synchronize()
        start=time.perf_counter();rs=pred(source=np.array(image)[:,:,::-1].copy(),stream=False)
        if dev=='mps':torch.mps.synchronize()
        return rs[0],time.perf_counter()-start
    try:result,seconds=forward(device)
    except (RuntimeError,NotImplementedError):
        if device!='mps':raise
        model.to('cpu');torch.mps.empty_cache();device='cpu';fallback=True;result,seconds=forward(device)
    boxes=[]
    if result.boxes is not None:
        for box in result.boxes:
            cid=int(box.cls.item());boxes.append({'class_id':cid,'class_name':str(model.names[cid]),'score':float(box.conf.item()),'xyxy':[float(v) for v in box.xyxy[0].tolist()]})
    drawn=image.copy();draw=ImageDraw.Draw(drawn)
    for b in boxes:
        x1,y1,x2,y2=b['xyxy'];draw.rectangle((x1,y1,x2,y2),outline='#a78bfa',width=max(2,image.width//400));draw.text((x1,max(0,y1-14)),f"{b['class_name']} {b['score']:.2f}",fill='#ffffff',stroke_width=1,stroke_fill='#18104b')
    buf=io.BytesIO();drawn.save(buf,format='PNG')
    answer={'status':'ok','task':'detection','model_id':manifest['model_id'],'model_sha256':manifest['sha256'],'classes':manifest['classes'],'detections':boxes,'image_size':list(image.size),'confidence_threshold':conf,'NMS_IoU':.7,'device':device,'cpu_fallback':fallback,'model_load_seconds':load_s,'inference_seconds':seconds,'rss_worker_bytes':psutil.Process().memory_info().rss,'annotated_png_base64':base64.b64encode(buf.getvalue()).decode(),'clinical_validation':False,'image_saved':False}
    del result,model,ck;gc.collect()
    if torch.backends.mps.is_available():torch.mps.empty_cache()
    return answer

def evaluate_archive(request):
    import torch,numpy as np,psutil,resource
    from PIL import Image,ImageOps
    from ultralytics.models.yolo.detect import DetectionPredictor
    model_id=request['model_id']
    approved=[r['model_id'] for r in json.loads((ROOT/'evaluation/vision/models_comparison.json').read_text()) if r['group']=='patologia_4']
    if model_id not in approved:raise ValueError('Modelo fuera de la comparación preregistrada')
    m=next(r for r in json.loads((ROOT/'evaluation/vision/models_comparison.json').read_text()) if r['model_id']==model_id)
    dataset=request['dataset'];jobs=dataset['cases']
    if not 1<=len(jobs)<=50:raise ValueError('Muestra fuera del límite congelado')
    torch.set_num_threads(2);start=time.perf_counter();ck=safe_checkpoint(m['path'],m['sha256']);model=(ck.get('ema') if ck.get('ema') is not None else ck['model']).float().eval();model.args=ck.get('train_args',{});model.pt_path=m['path'];load_s=time.perf_counter()-start
    pred=DetectionPredictor(overrides={'imgsz':m['input_size'],'conf':.001,'iou':.7,'max_det':300,'device':'cpu','batch':1,'rect':True,'save':False,'save_txt':False,'save_crop':False,'show':False,'verbose':False,'augment':False,'half':False,'project':str(ROOT/'.runtime/vision_eval'),'name':'volatile','exist_ok':True});pred.setup_model(model=model,verbose=False)
    output=[];latencies=[]
    with zipfile.ZipFile(dataset['archive_path']) as z:
        for job in jobs:
            raw=z.read(job['member'])
            if hashlib.sha256(raw).hexdigest()!=job['sha256']:raise ValueError('Imagen cambiada desde el manifiesto')
            with Image.open(io.BytesIO(raw)) as im:
                if im.size!=(job['width'],job['height']):raise ValueError('Dimensiones distintas de la referencia, no se repara')
                image=ImageOps.exif_transpose(im).convert('RGB')
            start=time.perf_counter();result=pred(source=np.array(image)[:,:,::-1].copy(),stream=False)[0];seconds=time.perf_counter()-start;latencies.append(seconds)
            detections=[]
            if result.boxes is not None:
                for b in result.boxes:detections.append({'class_id':int(b.cls.item()),'score':float(b.conf.item()),'xyxy':[float(v) for v in b.xyxy[0].tolist()]})
            output.append({'image_id':job['image_id'],'image_sha256':job['sha256'],'width':job['width'],'height':job['height'],'ground_truth':job['ground_truth'],'detections':detections,'latency_seconds':seconds})
            del result,image;gc.collect()
    perf={'device':'cpu','model_load_seconds':load_s,'N_images':len(output),'inference_mean_seconds':float(np.mean(latencies)),'inference_median_seconds':float(np.median(latencies)),'inference_std_seconds':float(np.std(latencies,ddof=1)) if len(latencies)>1 else None,'min_seconds':min(latencies),'max_seconds':max(latencies),'p90_seconds':float(np.quantile(latencies,.9,method='inverted_cdf')),'p95_seconds':float(np.quantile(latencies,.95,method='inverted_cdf')),'p99_seconds':None,'RSS_end_worker_bytes':psutil.Process().memory_info().rss,'peak_RSS_worker_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'first_inference_includes_initialization':True,'memory_scope':'single worker process, macOS ru_maxrss bytes; not whole system/Ollama'}
    del pred,model,ck;gc.collect()
    return {'status':'ok','model_id':model_id,'model_sha256':m['sha256'],'cases':output,'performance':perf,'independent':False,'clinical_validation':False}

def main():
    request=json.loads(sys.stdin.read())
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        if request.get('operation')=='inspect':answer=metadata(request['path'],request['sha256'])
        elif request.get('operation')=='inspect_all':
            answer=[]
            for m in request['models']:
                try:answer.append(metadata(m['path'],m['sha256']))
                except Exception as e:answer.append({'path':m['path'],'sha256':m['sha256'],'safe_inspection_error':type(e).__name__+': '+str(e)[:500]})
        elif request.get('operation')=='evaluate_archive':answer=evaluate_archive(request)
        else:answer=predict(request)
    print(json.dumps(answer,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':
    try:main()
    except Exception as e:print(json.dumps({'status':'error','error_type':type(e).__name__,'message':str(e)[:500]},ensure_ascii=False));sys.exit(1)
