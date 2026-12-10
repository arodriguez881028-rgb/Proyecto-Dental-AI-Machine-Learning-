import unittest
from io import BytesIO
from unittest.mock import patch
from pathlib import Path
from PIL import Image
from streamlit.testing.v1 import AppTest
from vision_adapter import synthetic_demo
from vision_presentation import score_band,estimate_quadrant,describe_detections,render_detections
ROOT=Path(__file__).resolve().parents[1]

class QuadrantDisplayTests(unittest.TestCase):
    def test_score_boundaries_and_invalid_values(self):
        for score,color in [(0,'rojo'),(.64999,'rojo'),(.65,'gris'),(.69999,'gris'),(.70,'amarillo'),(.79999,'amarillo'),(.80,'verde'),(.80001,'verde'),(1,'verde')]:
            self.assertEqual(score_band(score),color)
        for value in [float('nan'),float('inf'),-.1,1.1]:
            with self.assertRaises(ValueError):score_band(value)

    def test_patient_sides_for_both_orientations(self):
        boxes=[[10,10,30,30],[70,10,90,30],[10,70,30,90],[70,70,90,90]]
        for orientation,want in [('habitual',[1,2,4,3]),('mirror',[2,1,3,4])]:
            self.assertEqual([estimate_quadrant(b,(100,100),orientation,confirmed=True)['quadrant_id'] for b in boxes],want)

    def test_unconfirmed_crossing_and_invalid_boxes_abstain(self):
        self.assertIsNone(estimate_quadrant([70,10,90,30],(100,100),'habitual')['quadrant_id'])
        for box in [[40,10,60,30],[70,40,90,60],[-1,10,30,30]]:
            self.assertIsNone(estimate_quadrant(box,(100,100),'habitual',confirmed=True)['quadrant_id'])
        # User-adjusted separator changes upper/lower assignment without inference.
        self.assertEqual(estimate_quadrant([70,60,90,70],(100,100),'habitual',mid_y=.8,confirmed=True)['quadrant_id'],2)

    def test_render_uses_actual_box_score_colour_without_mutating_input(self):
        image=Image.new('RGB',(1000,1000),'white')
        raw=[dict(class_name='Caries',class_id=1,score=.9,xyxy=[700,200,900,400],quadrant_id=2,tooth_fdi='21',location_method='joint_model_class',quadrant_status='Predicción FDI')]
        import copy
        before=copy.deepcopy(raw)
        rows=describe_detections(raw,image.size,orientation='habitual',confirmed=True)
        self.assertEqual(rows[0]['quadrant_id'],2);self.assertEqual(raw,before)
        rendered=Image.open(BytesIO(render_detections(image,rows,guides=False)))
        self.assertEqual(rendered.getpixel((700,300)),(22,163,74));self.assertEqual(image.getpixel((700,300)),(255,255,255))

    def test_ui_uses_model_quadrant_without_geometric_controls(self):
        result=dict(status='ok',detections=[dict(class_id=24,class_name='Caries',model_class_name='21_caries',score=.91,xyxy=[450,20,600,100],tooth_fdi='21',quadrant_id=2,quadrant_status='Predicción conjunta',location_method='joint_model_class')],device='cpu',inference_seconds=.1,model_load_seconds=.2,total_worker_seconds=.3)
        with patch('vision_adapter.public_demo',return_value=synthetic_demo()),patch('vision_location_adapter.analyze_with_location',return_value=result) as inference:
            app=AppTest.from_file(str(ROOT/'platform_app.py')).run(timeout=20)
            next(r for r in app.radio if r.label=='Navegación').set_value('Dental AI Vision').run()
            self.assertFalse(app.exception)
            next(s for s in app.selectbox if s.label=='Modelo para localizar caries y cuadrante').select('Modelo 20: pieza FDI y patología conjuntamente (experimental)').run()
            next(r for r in app.radio if r.label=='Entrada').set_value('Panorámica pública DENTEX').run()
            self.assertFalse(any('Orientación' in s.label for s in app.selectbox))
            next(b for b in app.button if b.label=='Analizar experimentalmente').click().run(timeout=20)
            self.assertFalse(app.exception)
            self.assertTrue(any('cuadrante 2' in v.value and 'pieza FDI 21' in v.value for v in app.markdown))
            inference.assert_called_once();self.assertEqual(inference.call_args.kwargs['mode'],'joint')
            next(s for s in app.selectbox if s.label=='Modelo para localizar caries y cuadrante').select('Modelo 02: solo numeración FDI (sin detección de caries)').run()
            self.assertFalse(app.exception)
            self.assertFalse(any('Detección #1' in v.value for v in app.markdown))
            inference.assert_called_once()
if __name__=='__main__':unittest.main()
