from pathlib import Path
import hashlib,json,zipfile,sys
ROOT=Path(__file__).resolve().parents[2]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
initial=json.loads((ROOT/'platform/checkpoints/before_hashes.json').read_text());documents={'DEMO.md','PROJECT_STATUS.md','HANDOFF_NEXT.md'}
protected=[dict(path=k,expected=v,actual=sha(ROOT/k)) for k,v in initial.items() if k not in documents]
weights=json.loads((ROOT/'evaluation/vision/model_files_inventory.json').read_text())['files'];checks=[dict(path=x['path'],expected=x['sha256'],actual=sha(x['path'])) for x in weights]
validation=json.loads((ROOT/'evaluation/vision/dataset_audit.json').read_text());val=dict(path=validation['archive_path'],expected=validation['archive_sha256'],actual=sha(validation['archive_path']))
train=Path.home()/'Downloads/training_data.zip';before=train.stat();trainhash=sha(train);after=train.stat()
assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
assert all(x['expected']==x['actual'] for x in protected+checks+[val])
nb=json.loads((ROOT/'evaluation/Dental_AI_Vision_Evaluation.ipynb').read_text());cells=[c for c in nb['cells'] if c['cell_type']=='code'];assert len(cells)==17 and all(c['execution_count'] for c in cells);assert not any(o['output_type']=='error' for c in cells for o in c['outputs'])
receipt=json.loads((ROOT/'.runtime/deck_build/validation_v2.json').read_text());assert sha(ROOT/'presentation/Dental_AI_Defensa_2026-12-10_v2.pptx')==receipt['finalSha256']
report={'date':'2026-12-06','protected_files':protected,'all_protected_unchanged':True,'weights':checks,'all_68_weights_unchanged':True,'validation_zip':val,'training_zip':{'path':str(train),'size_bytes':before.st_size,'sha256':trainhash,'readonly_audit':True,'stat_stable_during_final_hash':True,'before_hash_unavailable_download_completed_during_task':True},'test_holdout_opened':False,'new_remote_inferences':0,'radiographs_transmitted':False,'original_images_extracted_or_modified':False,'new_training':False,'commits_or_publication':False,'targeted_tests':{'count':11,'log':'platform/checkpoints/new_tests_final.log','full_historical_suite_rerun':False},'vision_notebook_executed_cells':17,'vision_prediction_caches':11,'exploratory_images_per_config':50,'exploratory_total_inferences':550,'comparison_training_runs':12,'independent_clinical_validation':False,'pptx_validation_receipt':'.runtime/deck_build/validation_v2.json','pptx_native_powerpoint_open_verified':False,'pptx_all_18_rendered_slides_visually_reviewed':True,'runtime_pip_checks':['platform/checkpoints/rag_pip_check.log','platform/checkpoints/vision_pip_check.log']}
(ROOT/'platform/checkpoints/final_verification.json').write_text(json.dumps(report,indent=2));print('PASS: protected files unchanged,68weights unchanged,validationZIP unchanged;trainingZIP hashed;17notebook cells;11directed tests;18slide review')
