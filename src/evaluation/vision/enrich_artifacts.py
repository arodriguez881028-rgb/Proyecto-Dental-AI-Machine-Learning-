"""Derive tables, curves and report from immutable local prediction caches; no inference."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluate_exploratory import matched,iou,summarize
OUT=Path(__file__).resolve().parent

def run(records,selection):
    results=json.loads((OUT/'exploratory_metrics.json').read_text())['models']
    chosen=next(x for x in results if x['model_id']==selection['model_id'])
    cache=json.loads((OUT/'predictions'/chosen['prediction_cache']).read_text())
    cases=cache['cases'];classes=selection['classes'];pc=pd.DataFrame(chosen['per_class'])
    audit=json.loads((OUT/'training_dataset_audit.json').read_text())
    assert summarize(cases,classes)['aggregate']==chosen['aggregate']
    def save(fig,name):
        fig.text(.01,.005,'DENTEX training público, potencialmente visto · 50 imágenes · sin validación independiente',fontsize=8,color='#586c84')
        for ext in ['png','svg']:fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=250,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,6));names=[x['model_id'] for x in results];vals=[x['aggregate']['mAP50_95'] for x in results]
    ax.barh(names,vals,color=['#7952b3' if x==selection['model_id'] else '#0c8b87' for x in names]);ax.invert_yaxis();ax.set(xlim=(0,1),xlabel='mAP@50:95 (macro de 4 clases, AP 101 puntos)',title='Comparación exploratoria en una muestra común')
    for i,v in enumerate(vals):ax.text(v+.01,i,f'{v:.4f}',va='center',fontsize=9)
    ax.text(.99,.01,'05 = 06: mismos pesos, una sola inferencia\nInput original por modelo: 224 o 640',transform=ax.transAxes,ha='right',fontsize=9);save(fig,'exploratory_mAP')
    fig,ax=plt.subplots(figsize=(10,5));x=np.arange(4)
    for n,key,color in [(0,'precision','#0c8b87'),(1,'recall','#7952b3'),(2,'F1','#143455')]:ax.bar(x+(n-1)*.24,pc[key],.24,label=key,color=color)
    ax.set_xticks(x,[f"{v.replace('_',' ')}\nGT={n}" for v,n in zip(pc.class_name,pc.GT_objects)]);ax.set(ylim=(0,1.15),ylabel='Valor',title='Modelo 05 · confidence ≥0,25 y matching IoU ≥0,50');ax.legend();save(fig,'selected_precision_recall_by_class')
    curves=[];fig,ax=plt.subplots(figsize=(8,6))
    for cid,name in classes.items():
        cid=int(cid);ngt=sum(g['class_id']==cid for r in cases for g in r['ground_truth']);ranked=[]
        for row in cases:
            ps=[p for p in row['detections'] if p['class_id']==cid];gs=[g for g in row['ground_truth'] if g['class_id']==cid]
            ps,hits,_=matched(ps,gs,.5);ranked.extend((p['score'],t) for p,t in zip(ps,hits))
        ranked.sort(key=lambda t:t[0],reverse=True);tp=np.cumsum([t for _,t in ranked]);fp=np.cumsum([not t for _,t in ranked]);rec=tp/ngt;prec=tp/np.maximum(tp+fp,1)
        envelope=np.maximum.accumulate(prec[::-1])[::-1];ax.step(rec,envelope,where='post',label=name.replace('_',' '))
        curves.extend(dict(class_id=cid,score=float(sc),recall=float(re),precision=float(pr),precision_envelope=float(en)) for (sc,_),re,pr,en in zip(ranked,rec,prec,envelope))
    pd.DataFrame(curves).to_csv(OUT/'selected_pr_curve.csv',index=False);ax.set(xlim=(0,1),ylim=(0,1.03),xlabel='Recall',ylabel='Envolvente de precision',title='Modelo 05 · curvas PR, matching IoU ≥0,50');ax.legend();save(fig,'selected_PR')
    # Diagnostic confusion: score-ordered class-agnostic matching. Separate from class-aware AP.
    matrix=np.zeros((5,5),dtype=int);errors=[];ious=[]
    for row in cases:
        ps=sorted([p for p in row['detections'] if p['score']>=.25],key=lambda p:p['score'],reverse=True);gs=row['ground_truth'];m=iou([p['xyxy'] for p in ps],[g['xyxy'] for g in gs]);used=set()
        for k,p in enumerate(ps):
            options=[(m[k,j],j) for j in range(len(gs)) if j not in used and m[k,j]>=.5]
            if options:
                v,j=max(options);used.add(j);matrix[gs[j]['class_id'],p['class_id']]+=1
            else:matrix[4,p['class_id']]+=1
        for j,g in enumerate(gs):
            if j not in used:matrix[g['class_id'],4]+=1
        ranked,hits,values=matched(ps,gs,.5);tp=sum(hits);fp=len(hits)-tp;fn=len(gs)-tp;ious.extend(values)
        errors.append(dict(image_id=row['image_id'],GT=len(gs),TP=tp,FP=fp,FN=fn,mean_matched_IoU=float(np.mean(values)) if values else None))
    labels=[classes[str(i)].replace('_',' ') for i in range(4)]+['Fondo / sin match'];pd.DataFrame(matrix,index=labels,columns=labels).to_csv(OUT/'selected_confusion.csv')
    fig,ax=plt.subplots(figsize=(9,7));display=matrix.astype(float);display[4,4]=np.nan;ax.imshow(np.ma.masked_invalid(display),cmap='Purples');ax.set_xticks(range(5),labels,rotation=25,ha='right');ax.set_yticks(range(5),labels);ax.set(xlabel='Clase predicha',ylabel='Clase de referencia',title='Matriz diagnóstica · matching sin clase, IoU ≥0,50')
    for a in range(5):
        for b in range(5):ax.text(b,a,'NA' if (a,b)==(4,4) else str(matrix[a,b]),ha='center',va='center',color='white' if matrix[a,b]>matrix.max()/2 else '#17283f')
    save(fig,'selected_confusion');pd.DataFrame(errors).to_csv(OUT/'selected_errors_by_image.csv',index=False)
    (OUT/'selected_confusion_definition.json').write_text(json.dumps({'row':'reference','column':'prediction','matching':'predictions score-descending, class-agnostic, highest unused IoU>=.5; confidence>=.25','background_background':None,'TN_defined':False,'not_identical_to_class_aware_AP_matching':True,'matrix':matrix.tolist()},indent=2))
    fig,ax=plt.subplots(figsize=(8,5));ax.hist(ious,bins=np.linspace(.5,1,16),color='#0c8b87');ax.set(xlabel='IoU de TP (matching con clase)',ylabel='Cajas',title=f'Modelo 05 · distribución IoU de {len(ious)} TP');save(fig,'selected_IoU')
    fig,ax=plt.subplots(figsize=(8,5));ax.bar([audit['class_names'][str(i)] for i in range(4)],[audit['class_distribution'][str(i)] for i in range(4)],color='#7952b3');ax.tick_params(axis='x',rotation=15);ax.set(title='Anotaciones de patología en el training público completo',ylabel='Cajas (N total=3.529)');save(fig,'dataset_class_distribution')
    perf=[]
    for x in results:perf.append(dict(model_id=x['model_id'],**x['performance']))
    pd.DataFrame(perf).to_csv(OUT/'exploratory_performance.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,5));ax.barh(names,[x['performance']['inference_median_seconds']*1000 for x in results],color='#0c8b87');ax.invert_yaxis();ax.set(xlabel='Mediana ms/imagen · CPU · 50 imágenes',title='Latencia de inferencia, excluye importación y carga de pesos');save(fig,'exploratory_latency')
    g=chosen['aggregate'];p=chosen['performance']
    lines=['# Dental AI Vision — auditoría y evaluación local','','6 de diciembre de 2026. Pesos y datasets originales conservados. Inferencia CPU local secuencial; sin entrenamiento nuevo, test independiente ni acceso al holdout RAG.','','## Evidencia y procedencia','','Inventario: 68 archivos .pt, 41 hashes distintos y 20 entrenamientos. Clases verificadas mediante carga restringida `weights_only=True`, SHA-256 y allowlist tras inspección estática de pickle. Grupos: 12 patología4, 6 FDI32, 1 morfología4, 1 FDI/patología97. Los cinco Keras generales no son candidatos dentales. No se comparan métricas entre tareas diferentes.','','Datos públicos oficiales DENTEX: https://zenodo.org/records/7812323 y https://dentex.grand-challenge.org/data/ (CC BY 4.0). `training_data.zip`: 705 panorámicas de diagnóstico, 3.529 anotaciones; 705 decodificadas, cero corruptas y sin duplicados exactos de archivo/píxel dentro de ese grupo. Distribución: Impacted604, Caries2189, Periapical158, Deep578. Validation descargada: 51 archivos, 50 únicos, un grupo duplicado, sin etiquetas. Solapamiento exacto por hash de archivo train/validation: 0. No se verificaron duplicados aproximados ni separación por paciente.','','Las rutas originales Linux y sus particiones no se recuperaron. Estos datos públicos de entrenamiento pudieron usarse para crear los checkpoints. Descargar de nuevo no demuestra independencia. Las métricas siguientes son exploratorias; las métricas de validación independiente siguen NA en `vision_metrics.json`. No hay validación clínica.','','## Diseño de la comparación','','Se fijaron 50 imágenes válidas ordenadas por SHA256(file_name), tras exclusión de duplicados/ambigüedades, antes de inferir. No se estratificó ni ajustó tras observar resultados. Referencias: 262 cajas, cuatro clases presentes (46/173/14/29). Manifiesto con IDs, hashes y anotación original en `exploratory_dataset_manifest.json`.','','Los 12 entrenamientos de patología se evaluaron sobre las mismas imágenes: 11 configuraciones de pesos/input únicas, 550 inferencias. Modelos05/06 tienen el mismo hash y comparten predicciones y medición, sin contarlos como réplicas independientes. Se mantuvo input original 224 o640 según checkpoint; se comparan pipelines de cada modelo, no arquitectura aislada. Modelos14/15 producen las mismas predicciones en esta muestra, sin demostrar igualdad de parámetros.','','Letterbox rect=True, RGB float32/255, sin augmentation. AP: confidence mínima0,001, NMS IoU0,70, matching por clase a IoU0,50..0,95 cada0,05, interpolación por envolvente en101 puntos. Punto operativo fijo: confidence≥0,25 y matchingIoU≥0,50. AP no es el score jerárquico oficial completo de DENTEX. El código y tres fixtures sintéticos de matching/AP acompañan los resultados. No se cambiaron umbrales tras observar métricas.','','## Resultados comunes','','| Modelo | mAP50 | mAP50:95 | TP | FP | FN | F1 |','|---|---:|---:|---:|---:|---:|---:|']
    for x in results:
        a=x['aggregate'];lines.append(f"| {x['model_id']} | {a['mAP50']:.4f} | {a['mAP50_95']:.4f} | {a['TP']} | {a['FP']} | {a['FN']} | {a['F1']:.4f} |")
    lines+=['','## Selección provisional actual','',selection['selection_reason'],'',f"**{selection['model_id']} · YOLOv8s**, {selection['parameters']:,} parámetros, {selection['size_MiB']:.2f}MiB de checkpoint, input640. Arquitectura verificada por YAML/grafo guardado (C2f, depth0,33,width0,5), no inferida del nombre. Cambio desde Nano documentado en selection_decision.json; selección anterior preservada en checkpoints.",'',f"Precision={g['TP']}/({g['TP']}+{g['FP']})={g['precision']:.6f}; recall={g['TP']}/{g['GT_objects']}={g['recall']:.6f}; F1={2*g['TP']}/({2*g['TP']}+{g['FP']}+{g['FN']})={g['F1']:.6f}. IoU medio condicionado a los {g['TP']} TP={g['mean_IoU_matched']:.6f}; no representa todas las cajas.",'','| Clase | GT | TP | FP | FN | Precision | Recall | F1 | AP50:95 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in chosen['per_class']:lines.append(f"| {x['class_name']} | {x['GT_objects']} | {x['TP']} | {x['FP']} | {x['FN']} | {x['precision']:.4f} | {x['recall']:.4f} | {x['F1']:.4f} | {x['AP50_95']:.4f} |")
    lines+=['','## Errores y límites de las métricas','','Los 34 FN se concentran en Caries28, Periapical3, Deep2, Impacted1. La clase Periapical solo tiene14 referencias: no hacer afirmaciones firmes con ese soporte. No se adjudicaron errores clínicos por inspección humana. Cajas exactas, errores por imagen, PR y matriz diagnóstica se derivan de las referencias reales; no se envían radiografías a servicios ni se incrustan aquí.','','La matriz es diagnóstica: matching score-ordenado sin condición de clase, para mostrar confusiones; sus emparejamientos pueden diferir del matching por clase usado para AP. Fondo/fondo es NA, no un TN. No existen unidades negativas por paciente definidas: Accuracy, Specificity, MCC, Brier y ROC-AUC son NA. Dice no aplica a un detector sin máscaras. No se fabrican intervalos clínicos; cajas de una misma imagen y pacientes desconocidos impiden tratarlas como muestras independientes.','','El Nano obtuvo cero matches con estas panorámicas completas/input224. Esto sugiere incompatibilidad de escala/unidad de anotación con el uso anterior; no demuestra inutilidad en recortes. Se conservan sus resultados y controles técnicos, incluidas detecciones fuera de dominio en el control geométrico. No interpretar confidence como probabilidad clínica.','','## Recursos y reproducibilidad','',f"Modelo05 CPU: mediana{p['inference_median_seconds']:.6f}s, media{p['inference_mean_seconds']:.6f}s, p95{p['p95_seconds']:.6f}s, N=50. Primer caso incluye inicialización; importaciones/arranque y carga no se incluyen en estas latencias. Pico RSS del worker{p['peak_RSS_worker_bytes']/2**20:.2f}MiB, excluye Ollama/Streamlit y resto del equipo. No es una prueba de concurrencia ni de memoria total. MPS no benchmarkeado.",'','`build_inventory.py` y `build_artifacts.py` regeneran metadatos/figuras desde registros y cachés. El notebook Vision ejecutado verifica y muestra los resultados sin repetir inferencia. `evaluate_exploratory.py` vuelve a auditar el ZIP y usa cachés por hashes; si faltan, ejecuta workers CPU secuencialmente. Mantener el ZIP original en Downloads; no se extrajeron ni modificaron imágenes.','','Registros históricos: `models_comparison.csv` conserva checkpoint y última época por separado. Sus datasets/N originales no son verificables, por lo que no se presentan como comparables a esta muestra. El mAP histórico inusualmente cercano a mAP50:95 del Nano requiere su evaluador original para validarlo.','','El frontend acepta PNG/JPEG≤10MiB,≤16MP,≥32×32. Uploads y anotaciones solo en memoria; carga perezosa de un modelo en worker con red bloqueada y sin autodescargas. La prueba sobre panorámica pública sin etiquetas es funcional, distinta de esta evaluación anotada. No hay diagnóstico ni recomendación clínica.']
    (OUT/'VISION_MODELS_REPORT.md').write_text('\n'.join(lines)+'\n')
