"""Local-only audit of a user-downloaded public validation archive. No image upload."""
from pathlib import Path
from io import BytesIO
import zipfile,json,hashlib,collections
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
ARCHIVE=Path.home()/'Downloads/validation_data.zip'

def run():
    rows=[];hashes=collections.defaultdict(list);corrupt=[]
    with zipfile.ZipFile(ARCHIVE) as z:
        members=sorted(i for i in z.namelist() if i.lower().endswith(('.png','.jpg','.jpeg')) and '__MACOSX' not in i)
        annotations=[i for i in z.namelist() if i.lower().endswith(('.json','.txt','.xml','.yaml')) and '__MACOSX' not in i]
        for name in members:
            raw=z.read(name);h=hashlib.sha256(raw).hexdigest();hashes[h].append(name)
            try:
                with Image.open(BytesIO(raw)) as im:
                    w,hh=im.size;fmt=im.format;im.verify()
                rows.append(dict(member=name,sha256=h,width=w,height=hh,format=fmt,bytes=len(raw)))
            except (OSError,ValueError):corrupt.append(name)
    audit={'status':'public_unlabelled_validation_available_original_training_missing','public_validation_available':True,'archive_path':str(ARCHIVE),'archive_sha256':hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),'source_url':'https://zenodo.org/records/7812323','source_name':'DENTEX Challenge 2023, Sezgin Er and contributors','license':'CC BY 4.0','local_image_count':len(rows),'unique_image_count':len(hashes),'annotation_files':annotations,'labels_available':bool(annotations),'class_distribution_verified':None,'corrupt_images':corrupt,'exact_duplicate_groups':[names for names in hashes.values() if len(names)>1],'split_local':'official validation images, no ground truth in downloaded archive','original_training_available':False,'train_validation_test_counts':{'original_train':None,'downloaded_unlabelled_validation':len(rows),'final_test':None},'patient_identifiers':None,'patient_leakage_excluded':False,'cross_partition_duplicates_excluded':False,'test_opened':False,'human_ground_truth_created':False,'dimensions':dict(collections.Counter(f"{r['width']}x{r['height']}" for r in rows)),'images':rows,'limitations':['Validation pública disponible sin etiquetas','El entrenamiento original y sus particiones siguen ausentes','No se puede descartar que estos modelos hayan usado estas imágenes antes','No se deducen pacientes del nombre de archivo','Solo se auditan duplicados exactos dentro del ZIP, no entre particiones ni semánticos']}
    audit['demo_source']={'archive_path':str(ARCHIVE),'member':rows[0]['member'],'sha256':rows[0]['sha256'],'source_url':audit['source_url'],'license':audit['license']}
    (OUT/'dataset_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2));print('Audited locally:',len(rows),'images,',len(corrupt),'corrupt,',len(audit['exact_duplicate_groups']),'exact duplicate groups; labels files:',len(annotations))
    return audit
if __name__=='__main__':run()
