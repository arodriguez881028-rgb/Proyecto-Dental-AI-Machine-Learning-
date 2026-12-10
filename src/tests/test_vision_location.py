import unittest
from unittest.mock import patch
from vision_location_adapter import parse_fdi,analyze_with_location
from vision_adapter import synthetic_demo
from vision_presentation import describe_detections
class LocationTests(unittest.TestCase):
 def test_fdi_decoding(self):
  for label,q in [('11',1),('21_caries',2),('38_impacted',3),('48_deep_caries',4)]:self.assertEqual(parse_fdi(label)[1],q)
  for label in ['51','unknown','1','99']:self.assertEqual(parse_fdi(label),(None,None))
 def test_real_model_location_not_overwritten_by_image_geometry(self):
  raw={'class_name':'Caries','score':.9,'xyxy':[10,10,30,30],'quadrant_id':2,'quadrant_status':'FDI','tooth_fdi':'21','location_method':'joint_model_class'}
  self.assertEqual(describe_detections([raw],(100,100))[0]['quadrant_id'],2)
 def test_reported_legacy_rows_17_and_43_never_ask_for_guides(self):
  raw=[{'class_name':'Caries','score':.3298,'xyxy':[10,10,30,30],'tooth_fdi':'17','quadrant_id':None,'quadrant_status':'Orientación y guías pendientes de confirmar'},
       {'class_name':'Caries','score':.3158,'xyxy':[60,60,90,90],'tooth_fdi':'43','quadrant_id':None,'quadrant_status':'Orientación y guías pendientes de confirmar'}]
  out=describe_detections(raw,(100,100));self.assertEqual([r['quadrant_id'] for r in out],[1,4]);self.assertTrue(all('guías' not in r['quadrant_status'] for r in out))
 def test_no_quadrant_is_invented_for_pathology_only(self):
  raw={'class_name':'Caries','score':.9,'xyxy':[70,10,90,30]}
  self.assertIsNone(describe_detections([raw],(100,100),orientation='habitual',confirmed=True)[0]['quadrant_id'])
 def test_joint_label_decoded_without_second_model_or_score_change(self):
  out={'status':'ok','classes':{'0':'21_caries'},'cases':[{'image_size':[640,320],'detections':[{'class_id':0,'class_name':'21_caries','score':.83,'xyxy':[10,10,30,30]}],'latency_seconds':.1}],'performance':{'model_load_seconds':.1}}
  with patch('vision_location_adapter.run_location',return_value=out) as run,patch('vision_adapter.analyze_image') as pathology:
   result=analyze_with_location(synthetic_demo(),mode='joint');row=result['detections'][0]
   self.assertEqual(row['class_name'],'Caries');self.assertEqual(row['model_class_name'],'21_caries');self.assertEqual(row['quadrant_id'],2);self.assertEqual(row['score'],.83)
   pathology.assert_not_called();run.assert_called_once()
if __name__=='__main__':unittest.main()
