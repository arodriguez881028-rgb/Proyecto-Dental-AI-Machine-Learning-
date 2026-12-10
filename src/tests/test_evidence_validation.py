import unittest
from evidence_utils_v3 import validate_passage
from query_utils import classify_query
from clinical_context import IADT_SOURCE
from helpers import passage


class EvidenceTests(unittest.TestCase):
    def test_dentition_and_trauma(self):
        p = passage(source=IADT_SOURCE, page=79, stored_chunk_metadata={'index_metadata': {'index_version': 'v2'}})
        q = 'Intrusión de diente permanente'
        v = validate_passage(p, classify_query(q), q)['evidence_validation']
        self.assertIn('Dentición contextual incompatible', v['rejection_reasons'])
        self.assertIn('Tipo de traumatismo contextual diferente', v['rejection_reasons'])

    def test_maturity_review_only(self):
        p = passage(source=IADT_SOURCE, page=45, text='13.2 Dientes con desarrollo incompleto', stored_chunk_metadata={'index_metadata': {'index_version': 'v2'}})
        q = 'Avulsión permanente con ápice cerrado'
        v = validate_passage(p, classify_query(q), q)['evidence_validation']
        self.assertEqual(v['root_maturity_status'], 'possible_mismatch')
        self.assertFalse(v['generation_allowed'])

    def test_source_and_documented_missing_formulation(self):
        p = passage()
        for q, expected in [('Según AAPD, ¿qué indica para caries?', 'mismatch'), ('¿Qué dice la guía de AAPD sobre caries?', 'not_requested')]:
            v = validate_passage(p, classify_query(q), q)['evidence_validation']
            self.assertEqual(v['source_constraint_status'], expected)

    def test_empty_and_missing_metadata(self):
        v = validate_passage({'text': ''}, classify_query('caries'), 'caries')['evidence_validation']
        self.assertEqual(v['status'], 'excluded')
        self.assertFalse(v['generation_allowed'])
