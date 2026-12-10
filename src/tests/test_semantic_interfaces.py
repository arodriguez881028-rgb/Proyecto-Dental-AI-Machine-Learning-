import unittest
from semantic_evaluators import OllamaJudge,hybrid_decision
from query_understanding_semantic import SemanticQueryUnderstanding,LLMQueryUnderstanding


class SemanticInterfaceTests(unittest.TestCase):
    def test_judge_valid_and_malformed_outputs_fail_closed(self):
        model=OllamaJudge(transport=lambda _: {'message':{'content':'{"status":"sufficient"}'}})
        self.assertEqual(model.assess('consulta',[])['status'],'sufficient')
        self.assertFalse(model.assess('consulta',[])['generation_allowed'])
        broken=OllamaJudge(transport=lambda _: {'message':{'content':'not json'}})
        self.assertEqual(broken.assess('consulta',[])['status'],'unknown')
        with self.assertRaises(ValueError):OllamaJudge(base_url='https://external.example')

    def test_hybrid_veto_and_no_authorization(self):
        p={'possible_table':True,'evidence_validation':{'status':'candidate'}}
        r=hybrid_decision({'status':'sufficient'},[p])
        self.assertEqual(r['status'],'unknown');self.assertFalse(r['generation_allowed'])

    def test_model_timeout_abstains(self):
        def fail(_):raise TimeoutError()
        self.assertEqual(OllamaJudge(transport=fail).assess('consulta',[])['status'],'unknown')

    def test_query_extractor_preserves_dimensions(self):
        class Fake:
            last_usage={}
            def request(self,*args,**kwargs):
                return {'topics':['traumatologia'],'population':None,'dentition':'temporal','root_maturity':None,
                        'trauma_type':'avulsion','requested_organization':'IADT','pharmacological_intent':False,'negation':False,'comparison':False}
        r=LLMQueryUnderstanding(Fake()).understand('consulta')
        self.assertEqual(r['dentition'],'temporal');self.assertEqual(r['requested_organization'],'IADT')
        self.assertIsNone(r['population']);self.assertFalse(r['generation_allowed'])

    def test_invented_source_entity_does_not_filter_documents(self):
        from unittest.mock import patch
        layer=LLMQueryUnderstanding(None)
        output={'topics':['farmacologia'],'population':None,'dentition':None,'requested_organization':'SECIB','pharmacological_intent':True}
        with patch.object(layer,'understand',return_value=output):
            r=layer.classification_variant('Riesgos de fármacos para el dolor dental')
        self.assertIsNone(r['requested_organization'])
        self.assertIn('source_grounding_error',r['semantic_understanding'])
