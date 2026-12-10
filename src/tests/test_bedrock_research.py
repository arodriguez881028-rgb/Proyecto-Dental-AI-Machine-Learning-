import json
import tempfile
import unittest
from datetime import datetime,timezone
from pathlib import Path
from unittest.mock import Mock
from bedrock_research import BedrockResearchJudge,ResearchBlocked,budget_summary
from grounded_answers import digest


class ResearchTests(unittest.TestCase):
    def test_sufficiency_interface_never_marks_human_approval(self):
        judge=BedrockResearchJudge(phase='fixture')
        judge.request=Mock(return_value={'status':'sufficient'})
        r=judge.assess('Synthetic question',[])
        self.assertFalse(r['generation_allowed']);self.assertFalse(r['human_adjudicated'])

    def setup_files(self,p):
        messages=[{'role':'system','content':'Synthetic test'},{'role':'user','content':'Fixture'}]
        data={'authorization_granted':True,'authorization_sha256':'test-only','max_additional_usd':10,
              'max_attempts':2,'allowed_phases':['fixture']}
        (p/'authorization.json').write_text(json.dumps(data))
        (p/'pricing.json').write_text(json.dumps({'checked_at':datetime.now(timezone.utc).isoformat(),
            'rates':[{'usage':'EU-Nova2.0Lite-input-tokens','unit':'1K tokens','usd':'.000374'},
                     {'usage':'EU-Nova2.0Lite-output-tokens','unit':'1K tokens','usd':'.003157'}]}))
        (p/'availability.json').write_text(json.dumps({'status':'ACTIVE'}))
        (p/'fixture_suite.json').write_text(json.dumps({'cases':[{'id':'one','external_transfer_permitted':True,
            'input_messages_sha256':digest(messages)}]}))
        return messages,{'type':'object','required':['status'],'properties':{'status':{'const':'ok'}},'additionalProperties':False}

    def test_disabled_and_mismatched_input_never_create_client(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);messages,schema=self.setup_files(p);factory=Mock()
            j=BedrockResearchJudge(phase='fixture',case_id='one',folder=p,client_factory=factory)
            with self.assertRaises(ResearchBlocked):j.request(messages,schema)
            j.enabled=True
            with self.assertRaises(ResearchBlocked):j.request([{'role':'user','content':'tampered'}],schema)
            factory.assert_not_called()

    def test_timeout_durable_no_retry(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);messages,schema=self.setup_files(p);client=Mock()
            def timeout(**kw):
                self.assertIn('reserved',(p/'budget.jsonl').read_text());raise TimeoutError()
            client.converse.side_effect=timeout
            j=BedrockResearchJudge(phase='fixture',case_id='one',folder=p,enabled=True,client_factory=lambda:client)
            with self.assertRaises(ResearchBlocked):j.request(messages,schema)
            with self.assertRaises(ResearchBlocked):j.request(messages,schema)
            self.assertEqual(client.converse.call_count,1)
            self.assertEqual(budget_summary(p)['unknown_usage_attempts'],1)

    def test_success_cache_and_cost(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);messages,schema=self.setup_files(p);client=Mock()
            client.converse.return_value={'stopReason':'tool_use','output':{'message':{'content':[{'toolUse':{
                'name':'submit_evaluation','input':{'status':'ok'}}}]}},'usage':{'inputTokens':20,'outputTokens':10}}
            j=BedrockResearchJudge(phase='fixture',case_id='one',folder=p,enabled=True,client_factory=lambda:client)
            self.assertEqual(j.request(messages,schema),{'status':'ok'})
            self.assertEqual(j.request(messages,schema),{'status':'ok'})
            self.assertEqual(client.converse.call_count,1)
            self.assertGreater(budget_summary(p)['estimated_reported_usage_cost_usd'],0)
            self.assertFalse(budget_summary(p)['clinical_release_allowed'])


if __name__=='__main__':unittest.main()
