"""Derive local 16-class quadrant/pathology labels, no FDI labels or original writes."""
from pathlib import Path
import sys,json,hashlib,zipfile,collections,io
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'training/quadrant_pathology';DATA=ROOT/'.runtime/quadrant_pathology_data'
def run():
 DATA.mkdir(parents=True,exist_ok=True)
 archive=Path.home()/'Downloads/training_data.zip'
 names=[f'Q{q}_{p}' for q in range(1,5) for p in ['Impacted','Caries','Periapical_Lesion','Deep_Caries']]
 manifest=[];distribution={s:collections.Counter() for s in ['train','val']};problems=[]
 with zipfile.ZipFile(archive) as z:
  member='training_data/quadrant-enumeration-disease/train_quadrant_enumeration_disease.json';raw=z.read(member);data=json.loads(raw)
  qs={c['id']:int(c['name']) for c in data['categories_1']};paths={c['id']:c['name'].replace(' ','_') for c in data['categories_3']};pids={'Impacted':0,'Caries':1,'Periapical_Lesion':2,'Deep_Caries':3}
  annotations=collections.defaultdict(list)
  for a in data['annotations']:annotations[a['image_id']].append(a)
  ranked=sorted(data['images'],key=lambda im:hashlib.sha256(('quad16-split-v1:'+im['file_name']).encode()).hexdigest());cut=round(len(ranked)*.8)
  members={Path(n).name:n for n in z.namelist() if n.startswith('training_data/quadrant-enumeration-disease/') and n.endswith('.png')}
  for index,im in enumerate(ranked):
   split='train' if index<cut else 'val';w,h=im['width'],im['height'];lines=[];counts=collections.Counter()
   for a in annotations[im['id']]:
    if a.get('iscrowd',0):raise ValueError('Crowd annotation unsupported')
    q=qs[a['category_id_1']];pid=pids[paths[a['category_id_3']]];cid=(q-1)*4+pid;x,y,bw,bh=a['bbox']
    if not (bw>0 and bh>0 and x>=0 and y>=0 and x+bw<=w+.01 and y+bh<=h+.01):raise ValueError(f'Invalid source box image {im["id"]}')
    lines.append(f'{cid} {(x+bw/2)/w:.9f} {(y+bh/2)/h:.9f} {bw/w:.9f} {bh/h:.9f}');counts[names[cid]]+=1
   source=members[im['file_name']];content=z.read(source)
   with Image.open(io.BytesIO(content)) as pic:
    pic.load()
    if pic.size!=(w,h):raise ValueError('Image/reference shape mismatch')
    pic=pic.convert('RGB');pic.thumbnail((640,640),Image.Resampling.LANCZOS)
    target=DATA/'images'/split/f"{im['id']:04d}.png";target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():pic.save(target,format='PNG')
   labels=DATA/'labels'/split/(target.stem+'.txt');labels.parent.mkdir(parents=True,exist_ok=True);labels.write_text('\n'.join(lines)+'\n')
   manifest.append({'image_id':im['id'],'split':split,'source_member':source,'source_sha256':hashlib.sha256(content).hexdigest(),'original_size':[w,h],'derived_size':list(pic.size),'image_path':str(target),'class_counts':dict(counts)})
   distribution[split].update(counts)
   if (index+1)%100==0:print('Prepared',index+1,'/',len(ranked),flush=True)
 config={'path':str(DATA),'train':'images/train','val':'images/val','nc':16,'names':dict(enumerate(names))}
 (OUT/'data.yaml').write_text(json.dumps(config,indent=2));config['train']=str(OUT/'benchmark_train.txt');config['val']=str(OUT/'benchmark_val.txt')
 (OUT/'benchmark_data.yaml').write_text(json.dumps(config,indent=2))
 for split,n in [('train',32),('val',16)]:(OUT/f'benchmark_{split}.txt').write_text('\n'.join(x['image_path'] for x in manifest if x['split']==split)[:0] if False else '\n'.join([x['image_path'] for x in manifest if x['split']==split][:n])+'\n')
 out={'classes':names,'split_seed':'quad16-split-v1','train_N':cut,'val_N':len(ranked)-cut,'annotation_sha256':hashlib.sha256(raw).hexdigest(),'class_counts':{k:dict(v) for k,v in distribution.items()},'patient_ids_available':False,'original_pretraining_exposure_unknown':True,'independent_clinical_validation':False,'test_opened':False,'source_original_unmodified':True,'derived_images_max_side':640,'samples':manifest}
 assert not ({x['source_sha256'] for x in manifest if x['split']=='train'} & {x['source_sha256'] for x in manifest if x['split']=='val'})
 (OUT/'dataset_manifest.json').write_text(json.dumps(out,indent=2));print('Prepared',cut,'train,',len(ranked)-cut,'val;',sum(distribution['train'].values()),'train boxes;',sum(distribution['val'].values()),'val boxes',flush=True)
if __name__=='__main__':run()
