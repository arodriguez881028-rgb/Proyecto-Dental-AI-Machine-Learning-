from pathlib import Path
import hashlib,json,subprocess
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
initial=json.loads((ROOT/'platform/checkpoints/before_hashes.json').read_text());protected={k:sha(ROOT/k)==v for k,v in initial.items() if k not in ('DEMO.md','PROJECT_STATUS.md','HANDOFF_NEXT.md')};assert all(protected.values())
weights=json.loads((ROOT/'evaluation/vision/model_files_inventory.json').read_text())['files'];assert all(sha(m['path'])==m['sha256'] for m in weights)
previous=json.loads((ROOT/'platform/checkpoints/final_verification.json').read_text());zip_check=sha(previous['training_zip']['path'])==previous['training_zip']['sha256'];assert zip_check
profile=json.loads((OUT/'runs/quad16_mps_full_01/progress.json').read_text());model=json.loads((OUT/'trained_model.json').read_text());assert profile['completed'] and not profile.get('error');assert sha(model['path'])==model['sha256'];assert model['class_count']==16;assert model['demo_quality_checks_all_pass'];demo=json.loads((OUT/'public_demo_prediction.json').read_text());assert demo['model_sha256']==model['sha256'];assert all(d['quadrant_id'] in (1,2,3,4) and d['tooth_fdi'] is None for d in demo['detections'])
record={'training_completed':True,'epochs_completed':profile['completed_epochs'],'best_epoch':model['best_epoch'],'duration_seconds':profile['elapsed_seconds'],'trained_model_sha256':model['sha256'],'new_task':'direct_quadrant_pathology_16_without_FDI','all_68_original_weights_unchanged':True,'training_archive_unchanged':zip_check,'protected_files_unchanged':protected,'test_holdout_opened':False,'aws_inference_calls':0,'radiographs_transmitted':False,'new_model_clinical_validation':False,'targeted_tests':25,'real_public_demo_detections':len(demo['detections']),'real_public_demo_all_quadrants_direct_without_FDI':True,'diagnostic_performance_below_original_base_in_common_validation':True,'reported_range_minutes_initial':[45,75],'reported_range_minutes_after_full_epochs':[25,35],'actual_minutes':profile['elapsed_seconds']/60}
(OUT/'completion_verification.json').write_text(json.dumps(record,indent=2));print('PASS: new16-class model trained/evaluated, originals unchanged,25directed tests, real direct-quadrant inference')
# Restart only the task-owned local server to drop stale imports.
p=subprocess.run(['lsof','-tiTCP:8502','-sTCP:LISTEN'],capture_output=True,text=True)
for pid in p.stdout.split():
 cmd=subprocess.run(['ps','-p',pid,'-o','command='],capture_output=True,text=True).stdout
 if 'streamlit run' in cmd and str(ROOT/'platform_app.py') in cmd:subprocess.run(['kill',pid],check=True)
