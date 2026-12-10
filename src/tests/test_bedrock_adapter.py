import unittest
from unittest.mock import Mock
from bedrock_adapter import BedrockConfig,generate_remote,RemoteGenerationError,preflight
from helpers import QUESTION,passage,reviews_for


class BedrockAdapterTests(unittest.TestCase):
    def setUp(self):
        self.p=passage();self.kw=reviews_for(self.p)
        self.cfg=BedrockConfig(enabled=True,authorization_id='synthetic-unit-test-only')

    def test_disabled_missing_authorization_and_guard_never_create_client(self):
        factory=Mock()
        for cfg in [BedrockConfig(),BedrockConfig(enabled=True)]:
            with self.assertRaises(RemoteGenerationError):generate_remote(QUESTION,[self.p],config=cfg,client_factory=factory,**self.kw)
        with self.assertRaises(RemoteGenerationError):generate_remote(QUESTION,[self.p],config=self.cfg,client_factory=factory)
        factory.assert_not_called();self.assertEqual(preflight()['aws_calls_made'],0)

    def test_mock_success_binds_approved_evidence(self):
        client=Mock();client.converse.return_value={'output':{'message':{'content':[{'text':self.p['text']+' [F1, p. 1]'}]}},'usage':{'inputTokens':20,'outputTokens':10}}
        result=generate_remote(QUESTION,[self.p],config=self.cfg,client_factory=lambda:client,**self.kw)
        self.assertTrue(result['citation_validation']['valid'])
        self.assertEqual(client.converse.call_args.kwargs['modelId'],self.cfg.model_id)
        self.assertIn('approved_evidence',client.converse.call_args.kwargs['messages'][0]['content'][0]['text'])

    def test_provider_error_and_invented_citation(self):
        client=Mock();client.converse.side_effect=TimeoutError()
        with self.assertRaisesRegex(RemoteGenerationError,'proveedor'):generate_remote(QUESTION,[self.p],config=self.cfg,client_factory=lambda:client,**self.kw)
        client.converse.side_effect=None;client.converse.return_value={'output':{'message':{'content':[{'text':'Una afirmación [F9, p. 99]'}]}}}
        with self.assertRaisesRegex(RemoteGenerationError,'citas'):generate_remote(QUESTION,[self.p],config=self.cfg,client_factory=lambda:client,**self.kw)
