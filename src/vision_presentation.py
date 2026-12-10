"""Local display layer: score colours and actual model location fields only.
Does not alter checkpoint outputs, evaluation, weights, or save medical images.
"""
from io import BytesIO
import math
from PIL import ImageDraw, ImageFont

QUADRANTS = {1:'superior derecho', 2:'superior izquierdo', 3:'inferior izquierdo', 4:'inferior derecho'}
COLORS = {'verde':'#16a34a', 'amarillo':'#facc15', 'rojo':'#ef4444', 'gris':'#94a3b8'}
ORIENTATIONS = {'habitual', 'mirror'}


def score_band(score):
    score=float(score)
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Score fuera de rango')
    if score >= .80:return 'verde'
    if score >= .70:return 'amarillo'
    if score < .65:return 'rojo'
    return 'gris'


def estimate_quadrant(box, size, orientation=None, mid_x=.5, mid_y=.5, confirmed=False):
    """Centre-of-box location relative to user-adjusted guides; not an anatomical model.
    Any box crossing a guide is ambiguous; no single quadrant is assigned.
    """
    width,height=size
    if width<=0 or height<=0 or not 0 < mid_x < 1 or not 0 < mid_y < 1:
        raise ValueError('Guías o dimensiones inválidas')
    if orientation not in ORIENTATIONS or not confirmed:
        return {'quadrant_id':None,'quadrant_status':'Orientación y guías pendientes de confirmar'}
    x1,y1,x2,y2=map(float,box)
    if not all(math.isfinite(v) for v in (x1,y1,x2,y2)) or not (0<=x1<x2<=width and 0<=y1<y2<=height):
        return {'quadrant_id':None,'quadrant_status':'Caja fuera de límites; revisar'}
    vx,hy=width*mid_x,height*mid_y
    if x1<=vx<=x2 or y1<=hy<=y2:
        return {'quadrant_id':None,'quadrant_status':'Caja cruza una guía; cuadrante indeterminado'}
    left=(x1+x2)/2 < vx
    patient_right=left if orientation=='habitual' else not left
    upper=(y1+y2)/2 < hy
    quadrant=(1 if patient_right else 2) if upper else (4 if patient_right else 3)
    return {'quadrant_id':quadrant,'quadrant_status':'Estimación geométrica; requiere revisión'}


def describe_detections(detections, size, **settings):
    """Never infer anatomical quadrants from pixel position.
    Decode an explicit FDI prediction only to repair legacy cached result schemas.
    """
    from vision_location_adapter import parse_fdi
    rows=[]
    for i,raw in enumerate(detections,1):
        q=raw.get('quadrant_id')
        if q not in (1,2,3,4):q=None
        tooth=raw.get('tooth_fdi')
        method=raw.get('location_method')
        status=raw.get('quadrant_status')
        code,inferred=parse_fdi(tooth or raw.get('model_class_name',''))
        if not q and code and status!='Control no anatómico: sin cuadrante':
            q=inferred;tooth=code;method=method or 'FDI_model_class';status='Cuadrante del código FDI predicho por el modelo'
        if not q:
            status='Control no anatómico: sin cuadrante' if status=='Control no anatómico: sin cuadrante' else 'Este modelo no aporta un cuadrante predicho'
        rows.append({**raw,'quadrant_id':q,'tooth_fdi':tooth,'location_method':method,'quadrant_status':status or 'Cuadrante predicho por el modelo','detection_id':i,'score_band':score_band(raw['score'])})
    return rows


def render_detections(image, rows, orientation=None, mid_x=.5, mid_y=.5, confirmed=False, guides=True):
    """Render original coordinates and score; return PNG bytes in memory only."""
    canvas=image.copy();draw=ImageDraw.Draw(canvas);w,h=canvas.size
    line=max(2,round(w/400));font_size=max(14,round(w/100))
    try:font=ImageFont.truetype('DejaVuSans.ttf',font_size)
    except OSError:font=ImageFont.load_default(size=font_size)
    def label(text,x,y,color):
        bb=draw.textbbox((0,0),text,font=font);tw,th=bb[2]-bb[0]+12,bb[3]-bb[1]+12
        x=max(0,min(int(x),max(0,w-tw)));y=max(0,min(int(y),max(0,h-th)))
        draw.rectangle((x,y,x+tw,y+th),fill='#10233f',outline=color,width=max(1,line//2))
        draw.text((x+6,y+6-bb[1]),text,font=font,fill=color)
    if guides:
        vx,hy=round(w*mid_x),round(h*mid_y)
        draw.line((vx,0,vx,h),fill='#38bdf8',width=line)
        draw.line((0,hy,w,hy),fill='#38bdf8',width=line)
        if orientation in ORIENTATIONS:
            ids=[1,2,4,3] if orientation=='habitual' else [2,1,3,4]
            for q,(x,y) in zip(ids,[(8,8),(vx+8,8),(8,hy+8),(vx+8,hy+8)]):
                label(f'Q{q} estimado' if confirmed else f'Q{q} (guia)',x,y,'#38bdf8')
    for row in rows:
        color=COLORS[row['score_band']];x1,y1,x2,y2=row['xyxy'];draw.rectangle((x1,y1,x2,y2),outline=color,width=line*2)
        quadrant=(f"Q{row['quadrant_id']}"+(f" | pieza {row['tooth_fdi']}" if row.get('tooth_fdi') else "")) if row['quadrant_id'] else 'Q sin asignar'
        text=f"#{row['detection_id']} {row['class_name']} {row['score']*100:.1f}% | {quadrant}"
        label(text,x1,y1-font_size-16,color)
    buf=BytesIO();canvas.save(buf,format='PNG');return buf.getvalue()
