import unittest
from abstention import MESSAGES, abstain


class AbstentionTests(unittest.TestCase):
    def test_all_reasons_fail_closed(self):
        for key in MESSAGES:
            self.assertFalse(abstain(key)['generation_allowed'])
            self.assertEqual(abstain(key)['reason'], key)
        self.assertEqual(abstain('inventado')['reason'], 'error_tecnico')
