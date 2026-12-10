import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'evaluation/vision'))
from evaluate_exploratory import iou,summarize
class DetectionMetricTests(unittest.TestCase):
 def test_iou_geometry(self):self.assertAlmostEqual(float(iou([[0,0,10,10]],[[5,0,15,10]])[0,0]),1/3)
 def test_duplicate_prediction_gets_one_true_positive(self):
  gt=[{'class_id':0,'xyxy':[0,0,10,10]}];p=[{'class_id':0,'score':.9,'xyxy':[0,0,10,10]},{'class_id':0,'score':.8,'xyxy':[0,0,10,10]}]
  r=summarize([{'ground_truth':gt,'detections':p}],{'0':'fixture','1':'absent_fixture'})
  self.assertEqual(r['aggregate']['TP'],1);self.assertEqual(r['aggregate']['FP'],1);self.assertAlmostEqual(r['aggregate']['precision'],.5);self.assertEqual(r['aggregate']['mAP50'],1);self.assertIsNone(r['per_class'][1]['AP50'])
 def test_no_detections_is_missing_precision_and_zero_recall(self):
  r=summarize([{'ground_truth':[{'class_id':0,'xyxy':[0,0,10,10]}],'detections':[]}],{'0':'fixture'})
  self.assertIsNone(r['aggregate']['precision']);self.assertEqual(r['aggregate']['recall'],0);self.assertEqual(r['aggregate']['mAP50'],0);self.assertEqual(r['aggregate']['FN'],1)
if __name__=='__main__':unittest.main()
