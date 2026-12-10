import unittest
from helpers import passage
from citation_utils import validate_citations


class CitationTests(unittest.TestCase):
    def test_exact_and_invented_citations(self):
        p = passage()
        self.assertTrue(validate_citations(p['text'] + ' [F1, p. 1]', [p])['valid'])
        for answer in [p['text'] + ' [F2, p. 1]', p['text'] + ' [F1, p. 9]', 'Hay que prescribir antibióticos. [F1, p. 1]', p['text'], '']:
            self.assertFalse(validate_citations(answer, [p])['valid'])

    def test_uncited_additional_claim(self):
        p = passage()
        self.assertFalse(validate_citations(p['text'] + ' [F1, p. 1]\nOtra afirmación', [p])['valid'])

    def test_negation_or_condition_omission_rejected(self):
        p = passage(text='No se recomienda este procedimiento salvo indicación específica.')
        for answer in ['se recomienda este procedimiento salvo indicación específica. [F1, p. 1]',
                       'No se recomienda este procedimiento [F1, p. 1]']:
            self.assertFalse(validate_citations(answer, [p])['valid'])
