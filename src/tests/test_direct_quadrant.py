import unittest,json
from pathlib import Path
from vision_direct_quadrant import decode_direct_detection
from vision_presentation import describe_detections
ROOT=Path(__file__).resolve().parents[1]
class DirectQuadrantTests(unittest.TestCase):
 def test_direct_class_keeps_quad_and_pathology_without_fdi_or_geometry(self):
  raw={'class_name':'Q2_Caries','score':.81,'xyxy':[10,10,30,30],'class_id':5}
  decoded=decode_direct_detection(raw);self.assertEqual(decoded['quadrant_id'],2);self.assertEqual(decoded['class_name'],'Caries');self.assertIsNone(decoded['tooth_fdi']);self.assertEqual(decoded['score'],.81)
  self.assertEqual(describe_detections([decoded],(100,100))[0]['quadrant_id'],2)
 def test_invalid_quadrant_or_unrelated_class_rejected(self):
  for name in ['Q0_Caries','Q5_Caries','21_caries','Caries']:
   with self.assertRaises(ValueError):decode_direct_detection({'class_name':name})
 def test_frozen_split_is_disjoint_and_labels_match_annotation_counts(self):
  m=json.loads((ROOT/'training/quadrant_pathology/dataset_manifest.json').read_text());train={s['source_sha256'] for s in m['samples'] if s['split']=='train'};val={s['source_sha256'] for s in m['samples'] if s['split']=='val'}
  self.assertFalse(train&val);self.assertEqual(len(train),564);self.assertEqual(len(val),141)
  total=0
  for sample in m['samples']:
   p=Path(sample['image_path']);label=p.parent.parent.parent/'labels'/sample['split']/(p.stem+'.txt');rows=[line for line in label.read_text().splitlines() if line.strip()];self.assertEqual(len(rows),sum(sample['class_counts'].values()));total+=len(rows)
   for row in rows:
    c,*xywh=row.split();self.assertIn(int(c),range(16));self.assertTrue(all(0<=float(v)<=1 for v in xywh))
  self.assertEqual(total,3529)
if __name__=='__main__':unittest.main()

class DirectQuadrantUITests(unittest.TestCase):
 def test_direct_mode_shows_quadrant_and_no_fdi_column(self):
  from unittest.mock import patch
  from streamlit.testing.v1 import AppTest
  from vision_adapter import synthetic_demo
  seed=json.loads((ROOT/'evaluation/vision/best_pathology_checkpoint.json').read_text())
  model={**seed,'model_id':'quad16_fixture','class_count':16,'classes':{str(i):f'Q{q}_{p}' for i,(q,p) in enumerate((q,p) for q in range(1,5) for p in ['Impacted','Caries','Periapical_Lesion','Deep_Caries'])},'ready_for_experimental_demo':True,'demo_quality_checks_all_pass':True,'modality':'Panorámica completa','preprocessing':'fixture','selection_status':'fixture'}
  result={'status':'ok','detections':[decode_direct_detection({'class_name':'Q2_Caries','score':.86,'class_id':5,'xyxy':[10,10,100,100]})],'device':'cpu','inference_seconds':.1,'model_load_seconds':.1,'total_worker_seconds':.2}
  original_read=Path.read_text
  def read(path,*args,**kwargs):
   if str(path).endswith('training/quadrant_pathology/trained_model.json'):return json.dumps(model)
   return original_read(path,*args,**kwargs)
  with patch.object(Path,'read_text',read),patch('vision_adapter.public_demo',return_value=synthetic_demo()),patch('vision_location_adapter.analyze_with_location',return_value=result) as inference:
   app=AppTest.from_file(str(ROOT/'platform_app.py')).run(timeout=20)
   next(r for r in app.radio if r.label=='Navegación').set_value('Dental AI Vision').run()
   self.assertFalse(app.exception)
   next(r for r in app.radio if r.label=='Entrada').set_value('Panorámica pública DENTEX').run()
   next(b for b in app.button if b.label=='Analizar experimentalmente').click().run(timeout=20)
   self.assertFalse(app.exception);self.assertEqual(inference.call_args.kwargs['mode'],'direct')
   self.assertTrue(any('cuadrante 2' in v.value for v in app.markdown));table=app.dataframe[0].value
   self.assertNotIn('Pieza FDI',table.columns);self.assertEqual(table.iloc[0]['Color'],'verde');self.assertIn('Q2',table.iloc[0]['Cuadrante predicho'])
