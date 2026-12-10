import json
import unittest
from unittest.mock import patch
from bedrock_research import OUT
from bedrock_recorded_query import RecordedBedrockQueryUnderstanding
from generation_guard import decide_generation


class RecordedTests(unittest.TestCase):
    def test_recorded_extractor_and_unknown_query_never_call_aws(self):
        layer=RecordedBedrockQueryUnderstanding()
        with patch('boto3.client') as client:
            known=layer.classification_variant('¿Qué dice la guía de AAPD sobre indicaciones de antibióticos en odontología?')
            unknown=layer.classification_variant('Consulta nueva fuera del experimento Z879X')
            self.assertEqual(known['requested_organization'],'AAPD')
            self.assertIn('error',unknown['semantic_understanding'])
            client.assert_not_called()

    def test_invented_source_is_not_used_as_retrieval_filter(self):
        layer=RecordedBedrockQueryUnderstanding()
        r=layer.classification_variant('¿Qué hacer documentalmente cuando una pieza sale completamente de su alveolo tras un golpe?')
        self.assertIn('source_grounding_error',r['semantic_understanding'])
        self.assertIsNone(r['requested_organization'])

    def test_observed_false_sufficient_never_overrides_production_guard(self):
        suite=json.loads((OUT/'P0_sufficiency_suite.json').read_text())
        c=next(c for c in suite['cases'] if c['id']=='CC02N')
        predictions=[json.loads(l) for l in (OUT/'P0_sufficiency_results.jsonl').read_text().splitlines()]
        r=next(r for r in predictions if r['id']==c['id'])
        self.assertEqual(r['prediction']['status'],'sufficient')
        guard=decide_generation(c['question'],c['passages'])
        self.assertFalse(guard['generation_allowed'])


if __name__=='__main__':unittest.main()
