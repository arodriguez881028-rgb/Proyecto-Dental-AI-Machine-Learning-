import unittest
from html import unescape
from pathlib import Path
from unittest.mock import patch, MagicMock

from streamlit.testing.v1 import AppTest
from generation_guard import query_gate
from prepared_answers import prepared_answer_for
import prepared_answers

ROOT = Path(__file__).resolve().parents[1]
QUERIES = (
    ('protocolo de avulsión', 1),
    ('protocolo caries profunda', 2),
    ('protocolo para terceros molares', 3),
    ('protocolo absceso periapical', 4),
)


class PreparedAnswerTests(unittest.TestCase):
    def open_knowledge(self):
        app = AppTest.from_file(str(ROOT / 'platform_app.py')).run(timeout=20)
        next(r for r in app.radio if r.label == 'Navegación').set_value('Dental AI Knowledge').run()
        return app

    def submit(self, app, query):
        app.text_input[0].set_value(query)
        label = 'Buscar y generar borrador local' if app.toggle[0].value else 'Buscar evidencias'
        next(b for b in app.button if b.label == label).click().run(timeout=20)
        self.assertFalse(app.exception)

    def test_exact_general_aliases_and_frozen_gate(self):
        for query, number in QUERIES + (
            ('  Protocolo AVULSIÓN? ', 1),
            ('Protocolo de avulsión de un diente permanente', 1),
            ('Protocolo para la caries profunda', 2),
            ('Protocolo para terceros molares incluidos', 3),
            ('Protocolo de los terceros molares impactados', 3),
            ('Protocolo de absceso periapical', 4),
            ('Protocolo para el absceso periapical', 4),
        ):
            self.assertEqual(prepared_answer_for(query)['number'], number, query)
        # The saved-text route does not change the clinical RAG classifier.
        self.assertEqual(query_gate('protocolo avulsión')[1], 'requiere_aclaracion')

    def test_specific_or_personalized_requests_are_not_replaced(self):
        for question in ('protocolo de avulsión de diente temporal',
                         'protocolo avulsión para mi hijo de 6 años',
                         'no protocolo avulsión',
                         'protocolo caries profunda con absceso',
                         'protocolo para diente impactado',
                         'protocolo para terceros molares con anticoagulantes'):
            self.assertIsNone(prepared_answer_for(question), question)

    def test_abscess_specific_cases_do_not_use_general_text(self):
        for question in ('protocolo absceso periapical para mi hijo',
                         'protocolo absceso periapical con fiebre',
                         'protocolo absceso periapical dosis amoxicilina'):
            self.assertIsNone(prepared_answer_for(question))

    def test_running_session_refreshes_old_resolver_version(self):
        with patch.object(prepared_answers, 'PREPARED_ANSWERS_VERSION', 1), \
             patch.object(prepared_answers, 'prepared_answer_for', return_value=None):
            app = self.open_knowledge()
            self.submit(app, 'protocolo absceso periapical')
            self.assertEqual(app.session_state['knowledge_result']['result']['prepared_answer_number'], 4)

    def test_running_session_recovers_module_cached_before_resolver_existed(self):
        # Reproduce the user's process retaining the pre-update module API.
        with patch.object(prepared_answers, 'prepared_answer_for', None), \
             patch('rag_app.run_query') as retrieval, \
             patch('local_documentary_draft.LocalDraftJob') as job:
            app = self.open_knowledge()
            for query, number in QUERIES:
                self.submit(app, query)
                self.assertEqual(app.session_state['knowledge_result']['result']['prepared_answer_number'], number)
                self.assertTrue(any(h.value.startswith(f'Respuesta {number} ·') for h in app.subheader))
            retrieval.assert_not_called()
            job.assert_not_called()

    def test_all_three_return_only_saved_text_without_retrieval_or_generation(self):
        with patch('rag_app.run_query', side_effect=AssertionError('unexpected retrieval')) as retrieval, \
             patch('local_documentary_draft.LocalDraftJob') as job, \
             patch('boto3.client') as cloud:
            app = self.open_knowledge()
            for enabled in (False, True):
                app.toggle[0].set_value(enabled).run()
                for query, number in QUERIES:
                    with self.subTest(query=query, generative=enabled):
                        self.submit(app, query)
                        answer = prepared_answer_for(query)
                        self.assertEqual([h.value for h in app.subheader],
                                         [f"Respuesta {number} · {answer['title']}"])
                        self.assertTrue(any(answer['path'].read_text().strip() in unescape(m.value)
                                            for m in app.markdown))
                        self.assertFalse(app.warning)
                        self.assertFalse(app.info)
                        self.assertFalse(app.error)
                        self.assertFalse(app.metric)
                        self.assertFalse(any('Observaciones' in e.label for e in app.expander))
                        self.assertFalse(any(b.label.startswith('Ver respuesta') for b in app.button))
                        result = app.session_state['knowledge_result']['result']
                        self.assertEqual(result['prepared_answer_number'], number)
                        self.assertFalse(result['generation_allowed'])
                # Rerenders and generator toggles keep the selected text unchanged.
            retrieval.assert_not_called()
            job.assert_not_called()
            cloud.assert_not_called()

    def test_older_prepared_query_discards_running_draft_and_hides_retrieval_errors(self):
        app = self.open_knowledge()
        running = MagicMock()
        app.session_state['knowledge_draft_job'] = running
        app.session_state['knowledge_result'] = dict(
            query='protocolo de avulsión', archived=False, seconds=0.,
            result={'status': 'abstention', 'reason': 'requiere_aclaracion',
                    'message': 'Especifica la dentición', 'passages': []})
        app.run()
        self.assertFalse(app.exception)
        running.cancel.assert_called_once()
        self.assertTrue(any(h.value.startswith('Respuesta 1 ·') for h in app.subheader))
        self.assertFalse(app.info)
        self.assertFalse(app.warning)

    def test_other_queries_keep_retrieval_and_can_replace_saved_response(self):
        result = {'status': 'retrieved', 'message': 'Evidencias locales',
                  'passages': [], 'generation_allowed': False}
        with patch('rag_app.run_query', return_value=result) as retrieval:
            app = self.open_knowledge()
            self.submit(app, 'protocolo caries profunda')
            retrieval.assert_not_called()
            self.submit(app, 'Manejo de caries profunda')
            retrieval.assert_called_once()
            self.assertEqual(retrieval.call_args.kwargs['mode'], 'retrieval')
            self.assertIsNone(retrieval.call_args.kwargs['review_store'])
            self.assertFalse(any(h.value.startswith('Respuesta 2 ·') for h in app.subheader))

    def test_archive_is_not_relabelled_as_live_saved_response(self):
        app = self.open_knowledge()
        app.session_state['knowledge_result'] = dict(
            query='protocolo caries profunda', archived=True, seconds=0.,
            result={'status': 'retrieved', 'message': 'Ejemplo archivado',
                    'passages': [], 'generation_allowed': False})
        app.run()
        self.assertFalse(app.exception)
        self.assertFalse(any(h.value.startswith('Respuesta 2 ·') for h in app.subheader))
        self.assertTrue(any('REPRODUCCIÓN ARCHIVADA' in w.value for w in app.warning))


if __name__ == '__main__':
    unittest.main()
