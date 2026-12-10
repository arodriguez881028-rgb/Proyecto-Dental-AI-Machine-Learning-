import io,json,unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
from local_services import ollama_status,ensure_ollama
from streamlit.testing.v1 import AppTest
ROOT=Path(__file__).resolve().parents[1]
READY={'available':True,'models':['qwen3-embedding:0.6b'],'embedding_installed':True,'draft_installed':False}
DOWN={'available':False,'models':[],'embedding_installed':False,'draft_installed':False}
class LocalServiceTests(unittest.TestCase):
 def test_status_distinguishes_service_from_missing_embedding(self):
  opener=MagicMock();opener.open.return_value=io.BytesIO(json.dumps({'models':[{'name':'qwen3:1.7b'}]}).encode())
  with patch('local_services.build_opener',return_value=opener):
   state=ollama_status();self.assertTrue(state['available']);self.assertFalse(state['embedding_installed']);self.assertTrue(state['draft_installed'])
 def test_running_service_is_reused_without_starting_or_downloading(self):
  with patch('local_services.ollama_status',return_value=READY),patch('local_services.subprocess.Popen') as start:
   self.assertFalse(ensure_ollama()['started']);start.assert_not_called()
 def test_occupied_unresponsive_port_does_not_start_a_duplicate(self):
  with patch('local_services.ollama_status',return_value=DOWN),patch('local_services.socket.create_connection',return_value=MagicMock()),patch('local_services.subprocess.Popen') as start:
   state=ensure_ollama();self.assertFalse(state['available']);self.assertIn('ocupado',state['error']);start.assert_not_called()
 def test_missing_executable_has_actionable_error(self):
  with patch('local_services.ollama_status',return_value=DOWN),patch('local_services.socket.create_connection',side_effect=ConnectionRefusedError),patch('local_services.find_ollama',return_value=None):
   self.assertIn('ejecutable',ensure_ollama()['error'])
 def test_ui_explains_stopped_ollama_without_breaking_vision(self):
  result={'status':'abstention','reason':'error_tecnico','message':'La consulta no se ha podido completar por un error técnico.','details':['RuntimeError'],'passages':[],'generation_allowed':False}
  with patch('rag_app.run_query',return_value=result),patch('local_services.ollama_status',return_value=DOWN),patch('local_services.ensure_ollama',return_value={**READY,'started':True}) as start:
   app=AppTest.from_file(str(ROOT/'platform_app.py')).run(timeout=20)
   next(r for r in app.radio if r.label=='Navegación').set_value('Dental AI Knowledge').run();app.text_input[0].set_value('Manejo de caries profunda');next(b for b in app.button if b.label=='Buscar evidencias').click().run()
   self.assertFalse(app.exception);self.assertTrue(any('Ollama local no está activo' in e.value for e in app.error))
   next(b for b in app.button if b.label=='Iniciar Ollama local').click().run();start.assert_called_once();self.assertFalse(app.exception)
   next(r for r in app.radio if r.label=='Navegación').set_value('Dental AI Vision').run();self.assertFalse(app.exception)
if __name__=='__main__':unittest.main()
