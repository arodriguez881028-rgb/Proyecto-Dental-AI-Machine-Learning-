import unittest,sys
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from streamlit.testing.v1 import AppTest
ROOT=Path(__file__).resolve().parents[1]
from vision_adapter import validate_image,VisionError,analyze_image,synthetic_demo

class VisionAdapterTests(unittest.TestCase):
    def test_bad_image_rejected_before_worker(self):
        with patch('vision_adapter.subprocess.run') as run:
            with self.assertRaises(VisionError):analyze_image(b'not an image')
            run.assert_not_called()
    def test_bounds_and_format(self):
        for image,fmt in [(Image.new('RGB',(16,16)),'PNG'),(Image.new('RGB',(50,50)),'GIF'),(Image.new('RGB',(4100,4000)),'PNG')]:
            b=BytesIO();image.save(b,format=fmt)
            with self.assertRaises(VisionError):validate_image(b.getvalue())
    def test_synthetic_control_is_explicit_and_decodable(self):
        self.assertEqual(validate_image(synthetic_demo()).size,(640,320))
    def test_missing_model_has_controlled_error(self):
        with patch('vision_adapter.availability',return_value={'available':False}),patch('vision_adapter.subprocess.run') as run:
            with self.assertRaises(VisionError):analyze_image(synthetic_demo())
            run.assert_not_called()

class PlatformTests(unittest.TestCase):
    def test_navigation_does_not_start_vision_or_remote_clients(self):
        with patch('vision_adapter.subprocess.run') as worker,patch('boto3.client') as remote:
            app=AppTest.from_file(str(ROOT/'platform_app.py')).run(timeout=20)
            self.assertFalse(app.exception)
            for name in ['Dental AI Vision','Model Evaluation Dashboard','Arquitectura y metodología','Dental AI Knowledge','Inicio']:
                next(r for r in app.radio if r.label=='Navegación').set_value(name).run(timeout=20)
                self.assertFalse(app.exception,msg=name)
            worker.assert_not_called();remote.assert_not_called()
    def test_knowledge_always_uses_extract_only(self):
        result={'status':'retrieved','message':'Resultado local de prueba','passages':[],'generation_allowed':False}
        with patch('rag_app.run_query',return_value=result) as run,patch('boto3.client') as remote:
            app=AppTest.from_file(str(ROOT/'platform_app.py')).run(timeout=20)
            next(r for r in app.radio if r.label=='Navegación').set_value('Dental AI Knowledge').run()
            app.text_input[0].set_value('Consulta de prueba')
            next(b for b in app.button if b.label=='Buscar evidencias').click().run(timeout=20)
            self.assertFalse(app.exception);self.assertEqual(run.call_args.kwargs['mode'],'retrieval');self.assertIsNone(run.call_args.kwargs['review_store']);remote.assert_not_called()
    def test_knowledge_failure_does_not_break_vision(self):
        with patch('rag_app.run_query',return_value={'status':'abstention','message':'Servicio local no disponible','passages':[],'generation_allowed':False}):
            app=AppTest.from_file(str(ROOT/'platform_app.py')).run(timeout=20)
            next(r for r in app.radio if r.label=='Navegación').set_value('Dental AI Knowledge').run()
            app.text_input[0].set_value('Caries profunda');next(b for b in app.button if b.label=='Buscar evidencias').click().run()
            next(r for r in app.radio if r.label=='Navegación').set_value('Dental AI Vision').run()
            self.assertFalse(app.exception)
    def test_vision_missing_runtime_does_not_break_home(self):
        with patch('vision_adapter.availability',return_value={'available':False,'model':None}):
            app=AppTest.from_file(str(ROOT/'platform_app.py')).run(timeout=20)
            self.assertFalse(app.exception)
            next(r for r in app.radio if r.label=='Navegación').set_value('Dental AI Vision').run();self.assertFalse(app.exception)
            next(r for r in app.radio if r.label=='Navegación').set_value('Dental AI Knowledge').run();self.assertFalse(app.exception)
if __name__=='__main__':unittest.main()
