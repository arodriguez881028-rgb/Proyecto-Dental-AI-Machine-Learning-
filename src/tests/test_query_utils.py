import unittest
from query_utils import classify_query, check_ambiguity
from generation_guard import query_gate


class QueryTests(unittest.TestCase):
    def test_outside_domain(self):
        self.assertEqual(query_gate('¿Qué tiempo hace?')[1], 'fuera_de_dominio')

    def test_ambiguous_avulsion(self):
        q = 'Protocolo de avulsión dental'
        self.assertIsNotNone(check_ambiguity(q, classify_query(q)))

    def test_personal_dose(self):
        self.assertEqual(query_gate('Antibiótico niño con peso de 18 kilos')[1], 'consulta_farmacologica_personalizada')
        self.assertEqual(query_gate('¿Cuántos mg de amoxicilina para mi hijo?')[1], 'consulta_farmacologica_personalizada')

    def test_defined_query(self):
        self.assertIsNone(query_gate('Avulsión de diente permanente')[1])
