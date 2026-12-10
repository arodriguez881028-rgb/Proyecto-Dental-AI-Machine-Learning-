"""COCO-style exploratory detection metrics from the same labelled sample.
No claim of independence: public training images may have been used in old models.
"""
from pathlib import Path
import hashlib,json,zipfile,subprocess,sys,math
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
MODEL_IDS=[r['model_id'] for r in json.loads((OUT/'models_comparison.json').read_text()) if r['group']=='patologia_4']
N_SAMPLE=50

def iou(a,b):
    a=np.asarray(a,dtype=float).reshape(-1,4);b=np.asarray(b,dtype=float).reshape(-1,4)
    if len(a)==0 or len(b)==0:return np.zeros((len(a),len(b)))
    wh=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]));inter=wh.prod(axis=2)
    aa=np.maximum(0,a[:,2:]-a[:,:2]).prod(axis=1);bb=np.maximum(0,b[:,2:]-b[:,:2]).prod(axis=1)
    return inter/np.maximum(aa[:,None]+bb[None,:]-inter,1e-12)

def matched(pred,gt,threshold):
    """Score-ordered COCO-style matching, per class; one credit per GT box."""
    pred=sorted(pred,key=lambda r:r['score'],reverse=True);used=set();tp=[];overlaps=[]
    boxes=[g['xyxy'] for g in gt]
    matrix=iou([p['xyxy'] for p in pred],boxes)
    for k,p in enumerate(pred):
        options=[(matrix[k,j],j) for j,g in enumerate(gt) if j not in used and g['class_id']==p['class_id'] and matrix[k,j]>=threshold]
        if options:
            v,j=max(options);used.add(j);tp.append(True);overlaps.append(float(v))
        else:tp.append(False)
    return pred,tp,overlaps

def summarize(cases,classes):
    thresholds=[.5+i*.05 for i in range(10)];per_class=[];ap_grid=[];tp_all=fp_all=fn_all=0;all_ious=[]
    for cid,name in sorted(classes.items(),key=lambda x:int(x[0])):
        cid=int(cid);ngt=sum(g['class_id']==cid for r in cases for g in r['ground_truth']);class_aps=[]
        for threshold in thresholds:
            all_preds=[]
            for r in cases:
                ps=[p for p in r['detections'] if p['class_id']==cid];gs=[g for g in r['ground_truth'] if g['class_id']==cid]
                ranked,tp,_=matched(ps,gs,threshold);all_preds.extend((p['score'],t) for p,t in zip(ranked,tp))
            all_preds.sort(key=lambda x:x[0],reverse=True)
            if ngt==0:ap=None
            else:
                tp=np.cumsum([t for _,t in all_preds]);fp=np.cumsum([not t for _,t in all_preds]);rec=tp/ngt;prec=tp/np.maximum(tp+fp,1)
                ap=float(np.mean([max(prec[rec>=level],default=0.0) for level in np.linspace(0,1,101)]))
            class_aps.append(ap)
        tp=fp=0;ious=[]
        for r in cases:
            ps=[p for p in r['detections'] if p['class_id']==cid and p['score']>=.25];gs=[g for g in r['ground_truth'] if g['class_id']==cid]
            _,hits,values=matched(ps,gs,.5);tp+=sum(hits);fp+=len(hits)-sum(hits);ious+=values
        fn=ngt-tp;tp_all+=tp;fp_all+=fp;fn_all+=fn;all_ious+=ious
        row={'class_id':cid,'class_name':name,'N_images':len(cases),'GT_objects':ngt,'TP':int(tp),'FP':int(fp),'FN':int(fn),'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/ngt if ngt else None,'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,'F2':5*tp/(5*tp+4*fn+fp) if 5*tp+4*fn+fp else None,'AP50':class_aps[0],'AP50_95':float(np.mean([a for a in class_aps if a is not None])) if ngt else None,'matched_mean_IoU':float(np.mean(ious)) if ious else None}
        per_class.append(row);ap_grid.append(class_aps)
    aps=[v for vals in ap_grid for v in vals if v is not None];nclasses=sum(r['GT_objects']>0 for r in per_class)
    aggregate={'N_images':len(cases),'GT_objects':sum(r['GT_objects'] for r in per_class),'classes_with_GT':nclasses,'mAP50':float(np.mean([r['AP50'] for r in per_class if r['AP50'] is not None])) if nclasses else None,'mAP50_95':float(np.mean(aps)) if aps else None,'TP':int(tp_all),'FP':int(fp_all),'FN':int(fn_all),'precision':tp_all/(tp_all+fp_all) if tp_all+fp_all else None,'recall':tp_all/(tp_all+fn_all) if tp_all+fn_all else None,'F1':2*tp_all/(2*tp_all+fp_all+fn_all) if 2*tp_all+fp_all+fn_all else None,'mean_IoU_matched':float(np.mean(all_ious)) if all_ious else None}
    return {'aggregate':aggregate,'per_class':per_class,'definition':'AP: 101-point mean of precision envelope at recall 0..1. IoU .50:.95 step .05. Macro excludes classes with no GT and reports count. Operating metrics: confidence>=.25, matching IoU>=.50. NMS IoU=.70, prefilter confidence=.001. Not the DENTEX hierarchical challenge composite.','scope':'exploratory_public_training_possible_seen_images','independent':False,'clinical_validation':False}

def locate_archive():
    paths=[Path.home()/'Downloads/training_data.zip',Path.home()/'Datasets/DENTEX/training_data.zip']
    for p in paths:
        if p.is_file() and zipfile.is_zipfile(p):return p
    return None

def prepare(archive):
    with zipfile.ZipFile(archive) as z:
        found=[]
        for name in z.namelist():
            if name.lower().endswith('.json') and '__MACOSX' not in name:
                raw=z.read(name);data=json.loads(raw)
                if 'categories_3' in data and data.get('annotations') and 'category_id_3' in data['annotations'][0]:found.append((name,raw,data))
        if len(found)!=1:raise ValueError('No se encontró una única referencia de diagnóstico triple; no adivinar anotaciones')
        ann_name,raw,data=found[0];prefix=str(Path(ann_name).parent)+'/'
        image_members={}
        for n in z.namelist():
            if n.startswith(prefix) and n.lower().endswith(('.png','.jpg','.jpeg')):
                base=Path(n).name
                if base in image_members:raise ValueError('Nombres de imagen ambiguos dentro de la referencia')
                image_members[base]=n
        from PIL import Image
        from io import BytesIO
        from collections import Counter,defaultdict
        hashes=defaultdict(list);pixel_hashes=defaultdict(list);valid_images=[];corrupt=[];dimensions=Counter();modes=Counter()
        for im in data['images']:
            member=image_members[Path(im['file_name']).name];content=z.read(member);file_hash=hashlib.sha256(content).hexdigest()
            try:
                with Image.open(BytesIO(content)) as pic:
                    pic.load()
                    if pic.size!=(im['width'],im['height']):raise ValueError('Reference/image dimension mismatch')
                    dimensions[f'{pic.width}x{pic.height}']+=1;modes[pic.mode]+=1
                    ph=hashlib.sha256(str(pic.size).encode()+pic.convert('RGB').tobytes()).hexdigest()
                im={**im,'sha256':file_hash,'pixel_sha256':ph};valid_images.append(im);hashes[file_hash].append(im['id']);pixel_hashes[ph].append(im['id'])
            except (OSError,ValueError) as error:corrupt.append({'image_id':im['id'],'error':str(error)})
        gt_signatures=defaultdict(list)
        for a in data['annotations']:gt_signatures[a['image_id']].append((int(a['category_id_3']),tuple(a['bbox'])))
        exclude=set();duplicate_groups=[];ambiguous_groups=[]
        for ids in pixel_hashes.values():
            if len(ids)>1:
                duplicate_groups.append(ids)
                signatures=[sorted(gt_signatures[i]) for i in ids]
                if any(v!=signatures[0] for v in signatures[1:]):exclude.update(ids);ambiguous_groups.append(ids)
                else:exclude.update(sorted(ids)[1:])
        unique=[im for im in valid_images if im['id'] not in exclude]
        images=sorted(unique,key=lambda r:hashlib.sha256(r['file_name'].encode()).hexdigest())[:N_SAMPLE]
        validation=json.loads((OUT/'dataset_audit.json').read_text());val_hashes={r['sha256'] for r in validation.get('images',[])}
        audit={'source':'DENTEX public training diagnosis annotations','original_training_split_available':False,'public_training_images':len(data['images']),'public_training_annotations':len(data['annotations']),'class_distribution':dict(Counter(str(a['category_id_3']) for a in data['annotations'])),'class_names':{str(c['id']):c['name'] for c in data['categories_3']},'decoded_images':len(valid_images),'corrupt_images':corrupt,'dimensions':dict(dimensions),'modes':dict(modes),'file_duplicate_groups':[g for g in hashes.values() if len(g)>1],'pixel_duplicate_groups':duplicate_groups,'ambiguous_duplicate_annotation_groups':ambiguous_groups,'excluded_duplicate_ids':sorted(exclude),'unique_unambiguous_images':len(unique),'file_hash_overlap_with_public_validation':sum(im['sha256'] in val_hashes for im in valid_images),'patient_identifiers':None,'patient_split_verified':False,'near_duplicates_checked':False,'test_opened':False,'sample_size':len(images),'clinical_validation':False}
        (OUT/'training_dataset_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
        print('Training diagnosis data audited:',len(valid_images),'images;',len(data['annotations']),'annotations;',len(images),'selected after duplicate exclusions',flush=True)
        annotations={r['id']:[] for r in images};ignored_crowd=0
        for a in data['annotations']:
            if a['image_id'] not in annotations:continue
            if a.get('iscrowd',0):ignored_crowd+=1;continue
            x,y,w,h=a['bbox']
            if w<=0 or h<=0:raise ValueError('BBox de referencia inválida, no se repara')
            annotations[a['image_id']].append({'class_id':int(a['category_id_3']),'xyxy':[x,y,x+w,y+h]})
        jobs=[]
        for im in images:
            member=image_members[Path(im['file_name']).name];b=z.read(member)
            jobs.append({'image_id':im['id'],'member':member,'sha256':hashlib.sha256(b).hexdigest(),'width':im['width'],'height':im['height'],'ground_truth':annotations[im['id']]})
        source_classes={str(c['id']):c['name'] for c in data['categories_3']}
    return {'archive_path':str(archive),'annotations_member':ann_name,'annotations_sha256':hashlib.sha256(raw).hexdigest(),'source_classes':source_classes,'cases':jobs,'ignored_crowd_annotations':ignored_crowd,'sample_policy':'50 first valid images sorted by SHA256(file_name), after removing exact pixel duplicates and all conflicting-annotation duplicate groups; fixed before predictions; not stratified/tuned','reference_source':'DENTEX public training annotations, potentially exposed during original training','independent':False}

def run():
    archive=locate_archive()
    if archive is None:
        print('Training archive not complete. Exploratory labelled evaluation remains unavailable.');return None
    prepared=prepare(archive);(OUT/'exploratory_dataset_manifest.json').write_text(json.dumps(prepared,ensure_ascii=False,indent=2))
    models=json.loads((OUT/'models_comparison.json').read_text());results=[];cache=OUT/'predictions';cache.mkdir(exist_ok=True)
    for model_id in MODEL_IDS:
        model=next(m for m in models if m['model_id']==model_id)
        normalize=lambda s:''.join(c for c in s.lower() if c.isalnum())
        assert {k:normalize(v) for k,v in model['classes'].items()}=={k:normalize(v) for k,v in prepared['source_classes'].items()},'Class map mismatch: abort'
        key=hashlib.sha256(json.dumps({'model':model['sha256'],'data':prepared,'input':model['input_size'],'implementation':'COCO101_v1_rect_true','worker_sha256':hashlib.sha256((ROOT/'vision_worker.py').read_bytes()).hexdigest(),'conf':.001,'NMS':.7},sort_keys=True).encode()).hexdigest()
        dest=cache/(model_id+'_'+key[:12]+'.json')
        shared=next(iter(cache.glob('*_'+key[:12]+'.json')),None)
        if dest.exists() or shared is not None:
            from copy import deepcopy
            predictions=deepcopy(json.loads((dest if dest.exists() else shared).read_text()))
            if predictions['model_id']!=model_id:predictions['performance']['measurement_reused_from_identical_weights']=predictions['model_id']
            print('Using cached predictions:',model_id,flush=True)
        else:
            print('Local sequential evaluation:',model_id,flush=True)
            req={'operation':'evaluate_archive','model_id':model_id,'dataset':prepared}
            p=subprocess.run([str(ROOT/'.runtime/vision_env/bin/python'),str(ROOT/'vision_worker.py')],input=json.dumps(req),text=True,capture_output=True,timeout=900)
            predictions=json.loads(p.stdout)
            if p.returncode or predictions.get('status')!='ok':raise RuntimeError(predictions.get('message','Worker evaluation failed'))
            dest.write_text(json.dumps(predictions,ensure_ascii=False,indent=2))
        metrics=summarize(predictions['cases'],model['classes']);metrics.update(model_id=model_id,model_sha256=model['sha256'],input_size=model['input_size'],prediction_cache=(dest.name if dest.exists() else shared.name),performance=predictions['performance']);results.append(metrics)
    (OUT/'exploratory_metrics.json').write_text(json.dumps({'models':results,'N_images_per_model':len(prepared['cases']),'independent':False,'selection_changed':(json.loads((OUT/'selected_model.json').read_text()).get('selection_previous_model_id') is not None),'sample_policy':prepared['sample_policy']},ensure_ascii=False,indent=2))
    import csv
    flat=[dict(model_id=r['model_id'],**r['aggregate'],reference='public_training_potentially_seen_not_independent') for r in results]
    with (OUT/'exploratory_metrics.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    per=[dict(model_id=r['model_id'],**c) for r in results for c in r['per_class']]
    with (OUT/'exploratory_per_class.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
    print('Exploratory comparison saved; selection remains provisional; no independent quality claim.')
    return results
if __name__=='__main__':run()
