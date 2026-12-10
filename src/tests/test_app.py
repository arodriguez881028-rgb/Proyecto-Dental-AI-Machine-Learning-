import unittest
from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class StreamlitTests(unittest.TestCase):
    def test_publisher_revision_notice_is_visible_without_aws(self):
        p={'ref':'F1','source':'bp_antibiotictherapy-2.pdf','page':2,'text':'Fragmento sintético para comprobar el aviso de versión.'}
        result={'status':'retrieved','message':'Resultado de prueba.','passages':[p]}
        with patch('boto3.client') as client,patch('rag_app.run_query',return_value=result):
            app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=15)
            app.chat_input[0].set_value('Consulta de prueba sobre antibióticos').run(timeout=15)
            self.assertFalse(app.exception)
            self.assertTrue(any('2022' in w.value and '2026' in w.value for w in app.warning))
            client.assert_not_called()

    def test_archived_synthetic_demo_has_no_inference(self):
        with patch('boto3.client') as client:
            app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=15)
            checkbox=next(c for c in app.checkbox if c.label=='Ver piloto sintético archivado')
            checkbox.check().run(timeout=15)
            self.assertFalse(app.exception)
            self.assertTrue(any('Error registrado' in w.value for w in app.warning))
            app.selectbox[0].select('P02').run(timeout=15)
            self.assertFalse(app.exception)
            self.assertTrue(any('reproducción' in s.value for s in app.subheader))
            client.assert_not_called()

    def test_load_and_ambiguous_query(self):
        app = AppTest.from_file(str(ROOT / 'app.py')).run(timeout=15)
        self.assertFalse(app.exception)
        app.chat_input[0].set_value('Protocolo de avulsión dental').run(timeout=15)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state['messages']), 2)
        self.assertIn('dentición', app.session_state['messages'][-1]['content'])
        app.button[0].click().run(timeout=15)
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state['messages'], [])

    def test_error_message_in_chat(self):
        app = AppTest.from_file(str(ROOT / 'app.py')).run(timeout=15)
        with patch('rag_app.hybrid_retrieve', side_effect=RuntimeError('offline')):
            app.chat_input[0].set_value('caries profundas').run(timeout=15)
        self.assertFalse(app.exception)
        self.assertIn('error técnico', app.session_state['messages'][-1]['content'])

    def test_evidence_status_and_original_page_access(self):
        from io import BytesIO
        from PIL import Image
        out=BytesIO();Image.new('RGB',(2,2),'white').save(out,format='PNG')
        p={'ref':'F1','source':'Spanish-IADT-guidelines-FULL-new-REV-2.pdf','page':79,'text':'Fragmento sintético de prueba.',
           'evidence_validation':{'status':'excluded','rejection_reasons':['Incompatibilidad de prueba'],'review_reasons':[]}}
        result={'message':'Documento recuperado de prueba.','passages':[p]}
        app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=15)
        with patch('rag_app.run_query',return_value=result):
            app.chat_input[0].set_value('Consulta de prueba').run(timeout=15)
        self.assertFalse(app.exception)
        self.assertTrue(any('incompatible' in e.value for e in app.error))
        previews=[b for b in app.button if b.label=='Ver página original']
        self.assertEqual(len(previews),1)
        with patch('pdf_preview.render_original_page',return_value=out.getvalue()) as render:
            previews[0].click().run(timeout=15)
        self.assertFalse(app.exception);render.assert_called_once()
