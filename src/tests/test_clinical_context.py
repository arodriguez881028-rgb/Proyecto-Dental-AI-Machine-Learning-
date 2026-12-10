import unittest
from clinical_context import extract_clinical_context, IADT_SOURCE


class ContextTests(unittest.TestCase):
    def p(self, page, text=''):
        return {'source': IADT_SOURCE, 'page': page, 'text': text, 'stored_chunk_metadata': {'index_metadata': {'index_version': 'v2'}}}

    def test_specific_and_provisional_scopes(self):
        self.assertEqual(extract_clinical_context(self.p(21))['dentition'], 'permanente')
        self.assertEqual(extract_clinical_context(self.p(79))['dentition'], 'temporal')
        self.assertEqual(extract_clinical_context(self.p(45))['basis'], 'chapter_scope_provisional')
        self.assertFalse(extract_clinical_context(self.p(21))['generation_allowed'])

    def test_invalid_page_and_mixed_subheadings(self):
        self.assertEqual(extract_clinical_context(self.p('21'))['basis'], 'unknown')
        c = extract_clinical_context(self.p(45, '13.1 Dientes completamente desarrollados 13.2 Dientes con desarrollo incompleto'))
        self.assertEqual(set(c['root_maturity_heading_signals']), {'maduro', 'inmaduro'})
