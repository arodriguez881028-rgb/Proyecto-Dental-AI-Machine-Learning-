"""Build documentary audit only; no model training, no inference, no dataset writes."""
from pathlib import Path
import json,csv,hashlib,sys
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))

def run():
    files=json.loads((OUT/'model_files_inventory.json').read_text());metadata=json.loads((OUT/'model_metadata.json').read_text());records=[]
    sizes={r['path']:r['size_bytes'] for r in files['files']}
    def group(names):
        vals=list(names.values())
        if len(vals)==32 and all(v.isdigit() for v in vals):return 'FDI_32'
        if set(vals)=={'Impacted','Caries','Periapical_Lesion','Deep_Caries'}:return 'patologia_4'
        if set(vals)=={'Incisivos','Caninos','Premolares','Molares'}:return 'morfologia_4'
        if len(vals)>32 and any('caries' in v for v in vals):return 'FDI_patologia_97'
        return 'no_verificado'
    for m in metadata:
        p=Path(m['path']);args={}
        for line in (p.parent/'args.yaml').read_text().splitlines():
            if ': ' in line:
                k,v=line.split(': ',1);args[k]=v
        with (p.parent/'results.csv').open() as f:
            epochs=[{k.strip():v for k,v in r.items()} for r in csv.DictReader(f)]
        cm=m.get('checkpoint_metrics',{});last=epochs[-1]
        row={'model_id':p.parent.name,'path':str(p),'sha256':m['sha256'],'framework':'Ultralytics/PyTorch','architecture_training_argument':m.get('architecture',args.get('model')),'architecture_yaml':m.get('architecture_yaml'),'task':'detection','group':group(m.get('classes',{})),'class_count':m.get('class_count'),'classes':m.get('classes',{}),'input_size':m.get('input_size',int(args['imgsz'])),'size_bytes':sizes[str(p)],'size_MiB':sizes[str(p)]/1024**2,'epochs_recorded':len(epochs),'dataset_declared':m.get('training_dataset_path',args.get('data')),'split_declared':args.get('split'),'classes_authority':'checkpoint safely loaded' if 'classes' in m else 'NA: safe metadata inspection blocked','dataset_available':False,'evaluation_reference':'historical_training_validation_log_only','N_images':None,'N_objects':None,'independent_evaluation':False,'safe_inspection_error':m.get('safe_inspection_error')}
        for key,label in [('metrics/precision(B)','precision'),('metrics/recall(B)','recall'),('metrics/mAP50(B)','mAP50'),('metrics/mAP50-95(B)','mAP50_95')]:row['checkpoint_'+label]=cm.get(key);row['last_epoch_'+label]=float(last[key])
        row['checkpoint_epoch_matches']=[int(float(r['epoch'])) for r in epochs if all(abs(float(r[k])-cm[k])<.000011 for k in ['metrics/precision(B)','metrics/recall(B)','metrics/mAP50(B)','metrics/mAP50-95(B)'] if k in cm)] if cm else []
        records.append(row)
    (OUT/'models_comparison.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
    flat=[{**r,'classes':json.dumps(r['classes'],ensure_ascii=False),'checkpoint_epoch_matches':json.dumps(r['checkpoint_epoch_matches'])} for r in records]
    with (OUT/'models_comparison.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    selected=next(r for r in records if r['model_id']=='01_modelo2_patologia')
    selected={**selected,'selection_status':'provisional_technical_demo_not_proven_best','selection_reason':'Pequeño detector de cuatro patologías; procedencia y clases verificadas; copia idéntica en proyecto dedicado. No existe validation local común para demostrar un ganador.','modality':'Panorámicas y recortes descritos en el proyecto original. No validado en bitewing/periapical.','preprocessing':'Letterbox Ultralytics a imgsz=224, RGB, float32 /255, sin augmentation. Se conserva el tamaño de entrenamiento guardado, aunque inference.py original omite imgsz y usa un valor por defecto.','clinical_validation':False,'image_retention':False}
    if (OUT/'selected_model.json').is_file():
        configured=json.loads((OUT/'selected_model.json').read_text())
        if configured.get('model_id') in {r['model_id'] for r in records}:selected=configured
    (OUT/'selected_model.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2))
    audit={'status':'dataset_unavailable_user_confirmed','local_image_count':None,'class_distribution_verified':None,'labels_available':False,'duplicates':None,'corrupt_images':None,'train_validation_test_counts':None,'patient_identifiers':None,'patient_leakage_excluded':False,'cross_partition_duplicates_excluded':False,'test_opened':False,'human_ground_truth_created':False,'limitations':['Usuario confirma que no dispone de copia del dataset','Rutas Linux /home/javier no disponibles','No se convierten montajes de predicciones ni gráficos en dataset','No se presentan métricas históricas como evaluación independiente','Las cifras de instancias del README son declaraciones no verificables con imágenes locales']}
    if (OUT/'dataset_audit.json').is_file():
        existing=json.loads((OUT/'dataset_audit.json').read_text())
        if existing.get('public_validation_available'):audit=existing
    (OUT/'dataset_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
    metrics=[{'metric':k,'value':None,'numerator':None,'denominator':None,'N_images':None,'scope':'independent_validation','reason':'No existe validación independiente etiquetada; referencias públicas de training se evalúan aparte como exploratorias' if k not in ['ROC_AUC','PR_AUC','Brier','Accuracy','Specificity','Dice'] else 'No corresponde como métrica directa del detector de objetos sin unidad binaria/etiquetas definida'} for k in ['mAP50','mAP50_95','AP_per_class','Precision','Recall','F1','F2','IoU','TP','FP','FN','confusion_matrix','ROC_AUC','PR_AUC','Brier','Accuracy','Specificity','Dice']]
    (OUT/'vision_metrics.json').write_text(json.dumps({'model_id':selected['model_id'],'new_labelled_evaluation':False,'scope':'independent_validation_only','exploratory_labelled_results_file':'exploratory_metrics.json','metrics':metrics,'source':'local_audit','clinical_validation':False},ensure_ascii=False,indent=2))
    with (OUT/'vision_metrics.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows([{k:('NA' if v is None else v) for k,v in r.items()} for r in metrics])
    print(len(records),'runs inventoried; selected',selected['model_id'],'safe metadata',sum(r['classes_authority'].startswith('checkpoint') for r in records))
    return records
if __name__=='__main__':run()
