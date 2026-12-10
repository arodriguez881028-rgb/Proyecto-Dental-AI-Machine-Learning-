import json,time,unittest
from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from local_documentary_draft import prepare_request,validate_draft,LocalDraftError
ROOT=Path(__file__).resolve().parents[1]
PASSAGES=[{'ref':'F1','source':'fixture.pdf','page':1,'text':'Documento ficticio de prueba sobre caries.','metadata':{},'evidence_validation':{'status':'candidate'}}]
RESULT={'status':'retrieved','message':'Fragmentos locales de prueba','passages':PASSAGES,'generation_allowed':False}
class CompletedJob:
 def __init__(self,req):
  self.request=req;self.started=time.monotonic();self.error=None;self.cancelled=False
  self.result=validate_draft({'paragraphs':[{'text':'Borrador ficticio de prueba.','refs':['F1']}],'limitation':'Solo prueba técnica.'},req)
 def poll(self):return True
 def cancel(self):self.cancelled=True
class RunningJob(CompletedJob):
 def poll(self):return False

class DraftContractTests(unittest.TestCase):
 def test_no_context_unknown_query_and_personal_medication_blocked(self):
  for q,p in [('Protocolo caries profunda',[]),('Diente impactado',PASSAGES),('Antibiótico niño con peso de 18 kilos',PASSAGES)]:
   with self.assertRaises(LocalDraftError):prepare_request(q,p)
 def test_source_filter_and_excluded_fragments_respected(self):
  p=[{**PASSAGES[0],'metadata':{'organization':'AAPD'}},{**PASSAGES[0],'ref':'F2','metadata':{'organization':'AEMPS-PRAN'}},{**PASSAGES[0],'ref':'F3','metadata':{'organization':'AAPD'},'evidence_validation':{'status':'excluded'}}]
  req=prepare_request('Según AAPD, indicaciones de antibióticos en niños',p)
  self.assertEqual([x['ref'] for x in req['passages']],['F1'])
 def test_citations_checked_but_clinical_release_never_authorized(self):
  req=prepare_request('Protocolo caries profunda',PASSAGES)
  out=validate_draft({'paragraphs':[{'text':'Texto de prueba','refs':['F1']}],'limitation':''},req)
  self.assertEqual(out['status'],'draft');self.assertFalse(out['clinical_release_allowed']);self.assertFalse(out['semantic_support_verified'])
  with self.assertRaises(LocalDraftError):validate_draft({'paragraphs':[{'text':'Texto','refs':['F99']}],'limitation':''},req)
 def test_empty_paragraphs_remain_abstention(self):
  out=validate_draft({'paragraphs':[],'limitation':'Sin evidencia suficiente'},prepare_request('Protocolo caries profunda',PASSAGES));self.assertEqual(out['status'],'insufficient')

class DraftUITests(unittest.TestCase):
 def knowledge(self):
  app=AppTest.from_file(str(ROOT/'platform_app.py')).run(timeout=20)
  next(r for r in app.radio if r.label=='Navegación').set_value('Dental AI Knowledge').run();return app
 def test_toggle_only_never_starts_generation_and_default_is_off(self):
  with patch('local_documentary_draft.LocalDraftJob') as job:
   app=self.knowledge();self.assertFalse(app.toggle[0].value);app.toggle[0].set_value(True).run();self.assertFalse(app.exception);job.assert_not_called();app.toggle[0].set_value(False).run();job.assert_not_called()
 def test_enabled_search_generates_draft_and_off_clears_it(self):
  with patch('rag_app.run_query',return_value=RESULT) as retrieve,patch('local_documentary_draft.LocalDraftJob',side_effect=CompletedJob) as start,patch('boto3.client') as cloud:
   app=self.knowledge();app.toggle[0].set_value(True).run();app.text_input[0].set_value('Manejo de caries profunda')
   next(b for b in app.button if b.label=='Buscar y generar borrador local').click().run(timeout=20)
   self.assertFalse(app.exception);start.assert_called_once();self.assertEqual(retrieve.call_args.kwargs['mode'],'retrieval');self.assertIsNone(retrieve.call_args.kwargs['review_store']);cloud.assert_not_called()
   self.assertTrue(any('Borrador ficticio de prueba.' in v.value for v in app.markdown))
   app.toggle[0].set_value(False).run();self.assertFalse(app.exception);self.assertFalse(any('Borrador ficticio de prueba.' in v.value for v in app.markdown))
 def test_off_cancels_running_generation(self):
  jobs=[]
  def start(req):j=RunningJob(req);jobs.append(j);return j
  with patch('rag_app.run_query',return_value=RESULT),patch('local_documentary_draft.LocalDraftJob',side_effect=start):
   app=self.knowledge();app.toggle[0].set_value(True).run();app.text_input[0].set_value('Manejo de caries profunda')
   next(b for b in app.button if b.label=='Buscar y generar borrador local').click().run(timeout=20)
   self.assertFalse(app.exception);self.assertEqual(len(jobs),1);app.toggle[0].set_value(False).run();self.assertTrue(jobs[0].cancelled);self.assertFalse(app.exception)
 def test_impactado_shows_coverage_hint_and_question_list_download(self):
  r={'status':'abstention','reason':'fuera_de_dominio','message':'No reconocido','passages':[],'generation_allowed':False}
  with patch('rag_app.run_query',return_value=r):
   app=self.knowledge();app.text_input[0].set_value('Protocolo para diente impactado');next(b for b in app.button if b.label=='Buscar evidencias').click().run()
   self.assertFalse(app.exception);self.assertTrue(any('diente incluido' in i.value for i in app.info));self.assertTrue(any(b.label=='Descargar lista de preguntas' for b in app.get('download_button')))
   next(b for b in app.button if b.label=='Usar consulta de terceros molares incluidos').click().run()
   self.assertEqual(app.text_input[0].value,'Protocolo para terceros molares incluidos')
if __name__=='__main__':unittest.main()
