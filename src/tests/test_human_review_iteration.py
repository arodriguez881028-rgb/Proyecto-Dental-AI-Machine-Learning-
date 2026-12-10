"""Contratos de investigación: fixtures sintéticos, sin validación clínica."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from bedrock_research import BedrockResearchJudge, ResearchBlocked, budget_summary
import test_bedrock_research as research_fixtures


class VersionedResearchSuiteTests(unittest.TestCase):
    def test_new_suite_uses_same_global_ledger_and_exact_cache(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);messages,schema=research_fixtures.ResearchTests().setup_files(p)
            historic=(p/'fixture_suite.json').read_bytes()
            suite=json.loads(historic);suite['phase']='fixture'
            suite['cases'][0]['id']='new-output'
            child=p/'iteration';child.mkdir();path=child/'suite.json'
            path.write_text(json.dumps(suite))
            client=Mock();client.converse.return_value={
                'stopReason':'tool_use','usage':{'inputTokens':20,'outputTokens':10},
                'output':{'message':{'content':[{'toolUse':{'name':'submit_evaluation','input':{'status':'ok'}}}]}}}
            judge=BedrockResearchJudge(phase='fixture',case_id='new-output',folder=p,
                enabled=True,suite_path=path,client_factory=lambda:client)
            self.assertEqual(judge.request(messages,schema),{'status':'ok'})
            self.assertEqual(judge.request(messages,schema),{'status':'ok'})
            self.assertEqual(client.converse.call_count,1)
            self.assertEqual(budget_summary(p)['attempts'],1)
            self.assertFalse((child/'budget.jsonl').exists())
            self.assertEqual((p/'fixture_suite.json').read_bytes(),historic)

    def test_wrong_phase_cannot_create_client_or_reserve_budget(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);messages,schema=research_fixtures.ResearchTests().setup_files(p)
            suite=json.loads((p/'fixture_suite.json').read_text());suite['phase']='other'
            path=p/'new.json';path.write_text(json.dumps(suite));factory=Mock()
            judge=BedrockResearchJudge(phase='fixture',case_id='one',folder=p,
                enabled=True,suite_path=path,client_factory=factory)
            with self.assertRaises(ResearchBlocked):judge.request(messages,schema)
            factory.assert_not_called();self.assertFalse((p/'budget.jsonl').exists())

    def test_external_suite_cannot_create_client_or_reserve_budget(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as outside:
            p=Path(d);messages,schema=research_fixtures.ResearchTests().setup_files(p);factory=Mock()
            judge=BedrockResearchJudge(phase='fixture',case_id='one',folder=p,
                enabled=True,suite_path=Path(outside)/'suite.json',client_factory=factory)
            with self.assertRaises(ResearchBlocked):judge.request(messages,schema)
            factory.assert_not_called();self.assertFalse((p/'budget.jsonl').exists())
