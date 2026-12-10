"""Lightweight UI adapter. Never imports torch or sends image bytes to a service."""
from pathlib import Path
from io import BytesIO
import base64, json, os, subprocess, time
from PIL import Image,ImageOps,UnidentifiedImageError
ROOT=Path(__file__).resolve().parent
MAX_BYTES=10*1024*1024
MAX_PIXELS=16_000_000

class VisionError(RuntimeError):pass

def selected_model():
    p=ROOT/'evaluation/vision/selected_model.json'
    if not p.is_file():raise VisionError('No hay un modelo auditado configurado')
    m=json.loads(p.read_text())
    if not Path(m['path']).is_absolute():m['path']=str(ROOT/m['path'])  # repo: pesos en src/model/production
    return m

def validate_image(data):
    if not isinstance(data,bytes) or not data:raise VisionError('Selecciona una imagen PNG o JPEG')
    if len(data)>MAX_BYTES:raise VisionError('La imagen supera el límite de 10 MB')
    try:
        with Image.open(BytesIO(data)) as im:
            if im.format not in ('JPEG','PNG'):raise VisionError('Formato no admitido. Utiliza PNG o JPEG')
            if im.width*im.height>MAX_PIXELS:raise VisionError('La imagen supera 16 megapíxeles')
            if min(im.size)<32:raise VisionError('La imagen es demasiado pequeña (mínimo 32×32)')
            im.verify()
        with Image.open(BytesIO(data)) as im:
            im.load();return ImageOps.exif_transpose(im).convert('RGB')
    except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError) as e:raise VisionError('No se pudo decodificar la imagen') from e

def synthetic_demo():
    """Explicit technical control, no radiograph or invented anatomy/ground truth."""
    from PIL import ImageDraw
    image=Image.new('RGB',(640,320),'#202c42');d=ImageDraw.Draw(image)
    for i in range(12):
        x=45+i*46;d.rectangle((x,95,x+24,215),fill=(115+i*7,115+i*7,115+i*7))
    d.text((24,20),'CONTROL TECNICO SINTETICO - NO ES UNA RADIOGRAFIA',fill='white')
    b=BytesIO();image.save(b,format='PNG');return b.getvalue()

def public_demo():
    import zipfile
    audit=json.loads((ROOT/'evaluation/vision/dataset_audit.json').read_text());source=audit.get('demo_source')
    if not source:raise VisionError('No hay una imagen pública de demostración auditada')
    with zipfile.ZipFile(source['archive_path']) as z:data=z.read(source['member'])
    import hashlib
    if hashlib.sha256(data).hexdigest()!=source['sha256']:raise VisionError('La imagen de demo cambió desde su auditoría')
    validate_image(data)
    return data

def availability():
    try:
        m=selected_model();py=Path(os.environ.get('DENTAL_VISION_PYTHON',str(ROOT/'.runtime/vision_env/bin/python')))
        return {'available':Path(m['path']).is_file() and py.is_file(),'weights_present':Path(m['path']).is_file(),'runtime_present':py.is_file(),'model':m,'runtime':str(py)}
    except (VisionError,OSError,ValueError):return {'available':False,'weights_present':False,'runtime_present':False,'model':None}

def analyze_image(data,confidence=.25,device='cpu'):
    validate_image(data)
    if device not in ('cpu','mps'):raise VisionError('Dispositivo no admitido')
    if not .01<=float(confidence)<=.95:raise VisionError('Umbral fuera del intervalo permitido')
    state=availability()
    if not state['available']:raise VisionError('No están disponibles los pesos o el entorno local de Vision')
    req={'operation':'predict','image_base64':base64.b64encode(data).decode(),'confidence':confidence,'device':device}
    env=os.environ.copy();env.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',PYTHONUNBUFFERED='1')
    start=time.perf_counter()
    try:p=subprocess.run([state['runtime'],str(ROOT/'vision_worker.py')],input=json.dumps(req),text=True,capture_output=True,timeout=120,env=env)
    except subprocess.TimeoutExpired as e:raise VisionError('El análisis superó el tiempo máximo y se detuvo') from e
    try:result=json.loads(p.stdout)
    except (ValueError,TypeError) as e:raise VisionError('El proceso Vision no devolvió un resultado válido') from e
    if p.returncode or result.get('status')!='ok':raise VisionError('No se pudo ejecutar el modelo: '+result.get('message','error del entorno local'))
    result['total_worker_seconds']=time.perf_counter()-start
    return result
