"""Local pathology/FDI display adapter. Models execute sequentially, no weight fusion."""
from pathlib import Path
import base64,json,subprocess,time,re,math
from vision_adapter import ROOT,VisionError,validate_image

def parse_fdi(value):
    tooth=str(value).split('_',1)[0]
    return (tooth,int(tooth[0])) if re.fullmatch(r'[1-4][1-8]',tooth) else (None,None)

def location_model(mode='fdi'):
    if mode=='fdi':
        model=json.loads((ROOT/'evaluation/vision/selected_location_model.json').read_text())
        model.update(modality='Panorámicas completas; solo numeración FDI, sin diagnóstico de caries',preprocessing='Ultralytics letterbox rect=True, RGB float32 /255, input640, CPU, sin augmentation')
        return model
    if mode=='direct':return json.loads((ROOT/'training/quadrant_pathology/trained_model.json').read_text())
    if mode=='pathology_alt':return json.loads((ROOT/'evaluation/vision/best_pathology_checkpoint.json').read_text())
    if mode=='pathology':return json.loads((ROOT/'evaluation/vision/selected_model.json').read_text())
    model=next(m for m in json.loads((ROOT/'evaluation/vision/models_comparison.json').read_text()) if m['group']=='FDI_patologia_97')
    model.update(modality='Panorámicas completas; salida experimental de pieza FDI y patología',selection_status='experimental_joint_FDI_pathology',preprocessing='Ultralytics letterbox rect=True, RGB float32 /255, input guardado '+str(model['input_size'])+', CPU, sin augmentation')
    return model

def run_location(data,model,confidence):
    import os
    state_py=os.environ.get('DENTAL_VISION_PYTHON',str(ROOT/'.runtime/vision_env/bin/python'))
    req={'model_id':model['model_id'],'image_base64':base64.b64encode(data).decode(),'confidence':confidence}
    try:p=subprocess.run([state_py,str(ROOT/('vision_direct_quadrant_worker.py' if model.get('registry')=='direct_quadrant' else 'vision_all_models_worker.py' if model.get('registry')=='all_checkpoints' else 'vision_location_worker.py'))],input=json.dumps(req),text=True,capture_output=True,timeout=120)
    except (OSError,subprocess.TimeoutExpired) as e:raise VisionError('No se pudo ejecutar el localizador FDI') from e
    try:out=json.loads(p.stdout)
    except ValueError as e:raise VisionError('El localizador FDI no devolvió datos válidos') from e
    if p.returncode or out.get('status')!='ok':raise VisionError('Error del modelo FDI: '+out.get('message','error local'))
    return out

def analyze_with_location(data,confidence=.25,mode='fdi',device='cpu'):
    validate_image(data)
    if mode not in ('fdi','joint','pathology','pathology_alt','direct'):raise VisionError('Modo de localización no válido')
    if not math.isfinite(float(confidence)) or not .01<=confidence<=.95:raise VisionError('Umbral fuera de rango')
    t=time.perf_counter();model=location_model(mode)
    if mode=='pathology':
        from vision_adapter import analyze_image
        result=analyze_image(data,confidence=confidence,device=device)
        result['detections']=[{**d,'quadrant_id':None,'tooth_fdi':None,'location_method':'pathology_only','quadrant_status':'Este modelo solo predice patología, sin pieza ni cuadrante'} for d in result['detections']]
    else:
        out=run_location(data,model,confidence);case=out['cases'][0];rows=[]
        names={'caries':'Caries','deep_caries':'Deep_Caries','periapical_lesion':'Periapical_Lesion','impacted':'Impacted'}
        for d in case['detections']:
            if mode=='direct':
                from vision_direct_quadrant import decode_direct_detection
                rows.append(decode_direct_detection(d));continue
            tooth,q=parse_fdi(d['class_name'])
            name=names[d['class_name'].split('_',1)[1]] if mode=='joint' else d['class_name']
            rows.append({**d,'model_class_name':d['class_name'],'class_name':name,'tooth_fdi':tooth,'quadrant_id':q,'fdi_score':None,'association_IoU':None,'location_method':'joint_model_class' if mode=='joint' else 'pathology_only' if mode=='pathology_alt' else 'FDI_model_class','quadrant_status':'Este modelo solo predice patologías, sin cuadrante' if mode=='pathology_alt' else 'Cuadrante del código FDI predicho por el modelo'})
        result={'status':'ok','model_id':model['model_id'],'model_sha256':model['sha256'],'classes':out['classes'],'detections':rows,'image_size':case['image_size'],'confidence_threshold':confidence,'NMS_IoU':.7,'device':'cpu','cpu_fallback':False,'model_load_seconds':out['performance']['model_load_seconds'],'inference_seconds':case['latency_seconds'],'clinical_validation':False,'image_saved':False,'localization':{'model_id':model['model_id'],'method':'direct_quadrant_pathology_class' if mode=='direct' else 'joint_FDI_pathology_class' if mode=='joint' else 'FDI_numeration_only','validated_clinically':False}}
    result['total_worker_seconds']=time.perf_counter()-t
    return result
