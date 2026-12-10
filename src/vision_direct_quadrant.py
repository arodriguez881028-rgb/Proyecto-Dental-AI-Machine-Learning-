"""Decode the new model's explicit quadrant/pathology classes, without FDI or geometry."""
import re
PATHOLOGIES={'Impacted','Caries','Deep_Caries','Periapical_Lesion'}

def decode_direct_detection(raw):
    label=raw.get('model_class_name',raw['class_name'])
    match=re.fullmatch(r'Q([1-4])_(Impacted|Caries|Deep_Caries|Periapical_Lesion)',label)
    if not match:raise ValueError('Clase no válida del modelo directo de cuadrantes')
    return {**raw,'model_class_name':label,'class_name':match.group(2),'quadrant_id':int(match.group(1)),
        'tooth_fdi':None,'location_method':'direct_quadrant_pathology_model',
        'quadrant_status':'Cuadrante y patología predichos directamente por el modelo; sin FDI'}
