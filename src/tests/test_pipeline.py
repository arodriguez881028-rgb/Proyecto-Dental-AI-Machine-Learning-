import unittest
from pathlib import Path
from unittest.mock import patch
from rag_app import run_query, answer_question
from generation_utils import generate_answer, GenerationDisabled
from helpers import passage, reviews_for, QUESTION


class PipelineTests(unittest.TestCase):
    def test_document_mode_and_rag_abstention(self):
        p = passage()
        with patch('rag_app.hybrid_retrieve', return_value=[p]):
            result = run_query(QUESTION, Path('unused'))
            self.assertEqual(result['status'], 'retrieved')
            self.assertEqual(len(result['passages']), 1)
            result = run_query(QUESTION, Path('unused'), mode='rag')
            self.assertEqual(result['status'], 'abstention')
            self.assertFalse(result['generation_allowed'])

    def test_failure_empty_and_ambiguous(self):
        with patch('rag_app.hybrid_retrieve', side_effect=RuntimeError('Ollama no disponible')):
            self.assertEqual(run_query(QUESTION, Path('unused'))['reason'], 'error_tecnico')
        with patch('rag_app.hybrid_retrieve', return_value=[]):
            self.assertEqual(run_query(QUESTION, Path('unused'))['reason'], 'evidencia_insuficiente')
        self.assertEqual(run_query('avulsión', Path('unused'))['reason'], 'requiere_aclaracion')

    def test_mock_and_no_paid_bypass(self):
        p = passage()
        result = generate_answer(QUESTION, [p], backend='mock', **reviews_for(p))
        self.assertEqual(result['backend'], 'mock')
        self.assertTrue(result['citation_validation']['valid'])
        with self.assertRaises(GenerationDisabled):
            generate_answer(QUESTION, [p], backend='bedrock', **reviews_for(p))
        with self.assertRaises(GenerationDisabled):
            answer_question(QUESTION, [p])

    def test_diversity(self):
        passages = [passage(chunk_id=f'fixture{i}', page=1 if i < 3 else 2) for i in range(5)]
        with patch('rag_app.hybrid_retrieve', return_value=passages):
            result = run_query(QUESTION, Path('unused'))
        self.assertEqual(len(result['passages']), 2)

    def test_optional_understanding_and_source_constraint(self):
        from query_utils import classify_query
        class Understanding:
            def classification_variant(self,q):
                return {**classify_query(q),'topics':['caries'],'clinical_scope':'odontologia','requested_organization':'AAPD'}
        with patch('rag_app.hybrid_retrieve',return_value=[passage()]):
            result=run_query('Consulta documental',Path('unused'),understanding=Understanding())
        self.assertEqual(result['reason'],'fuente_no_disponible')
        self.assertFalse(result['generation_allowed'])
