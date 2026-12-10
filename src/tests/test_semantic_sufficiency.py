import unittest
from helpers import passage, reviews_for, QUESTION
from semantic_sufficiency import assess_sufficiency
from semantic_sufficiency_experimental import assess_components


class SufficiencyTests(unittest.TestCase):
    def test_overlap_does_not_authorize(self):
        self.assertEqual(assess_sufficiency(QUESTION, [passage()])['status'], 'unknown')

    def test_adjudication_bound_to_exact_inputs(self):
        p = passage()
        review = reviews_for(p)['adjudication']
        self.assertEqual(assess_sufficiency(QUESTION, [p], review)['status'], 'sufficient')
        self.assertEqual(assess_sufficiency(QUESTION + ' en niños', [p], review)['status'], 'unknown')
        p['text'] += ' cambiado'
        self.assertEqual(assess_sufficiency(QUESTION, [p], review)['status'], 'unknown')

    def test_empty(self):
        self.assertNotEqual(assess_sufficiency(QUESTION, [])['status'], 'sufficient')

    def test_experimental_integrity_and_negations(self):
        p = passage(text='El tratamiento de caries contempla criterios que se describen en esta sección documental de prueba.')
        self.assertEqual(assess_components('Tratamiento de caries', [p])['status'], 'sufficient')
        self.assertFalse(assess_components('Tratamiento de caries', [p])['generation_allowed'])
        self.assertEqual(assess_components('Comparar tratamiento de caries', [p])['status'], 'unknown')
        p['possible_table'] = True
        self.assertEqual(assess_components('Tratamiento de caries', [p])['status'], 'unknown')

    def test_experimental_result_never_promoted_by_guard(self):
        from generation_guard import decide_generation
        p = passage(text='El tratamiento de caries contempla criterios que se describen en esta sección documental de prueba.')
        self.assertEqual(assess_components('Tratamiento de caries', [p])['status'], 'sufficient')
        self.assertFalse(decide_generation('Tratamiento de caries', [p])['generation_allowed'])
