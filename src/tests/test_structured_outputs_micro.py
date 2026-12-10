"""Parsing/transport tests: fictitious fixtures or archived bytes, zero inference."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch
from botocore.session import get_session
from botocore.validate import validate_parameters
from structured_output_parser import parse_response
from structured_output_adapters import (build_request,decode,MODES,TOOL,REFERENCE_SCHEMA,TRANSPORT_SCHEMA)
import structured_microbenchmark as micro
from grounded_answers import digest


def fixture():
    c=micro.cases()[0]
    logical={'status':'answer','claims':[{'id':'one','text_es':'En R31 se sugiere T31 en lugar de T32 solo si C31.',
       'component_ids':[p['id'] for p in c['components']],
       'evidence':[{'ref':'F1','quote':c['passages'][0]['text']}]}]}
    return c,{'result':logical}


class ExplicitParserTests(unittest.TestCase):
    def test_strict_and_fenced_objects_preserve_all_fields(self):
        value={'result':{'status':'abstention','reason':'Falta información ñ.'}}
        body=json.dumps(value,ensure_ascii=False,indent=2)
        for raw in (body,' \n```json\n'+body+'\n```\n '):
            parsed=parse_response(raw,schema=TRANSPORT_SCHEMA)
            self.assertTrue(parsed['accepted']);self.assertEqual(parsed['object'],value)
            self.assertEqual(raw[parsed['object_start_char']:parsed['object_end_char']],parsed['object_text'])
            self.assertEqual(raw.encode()[parsed['object_start_byte']:parsed['object_end_byte']].decode(),parsed['object_text'])
            self.assertFalse(parsed['historical_metrics_modified']);self.assertIsNone(parsed['semantic_validity'])

    def test_crlf_capitalized_label_and_whitespace(self):
        parsed=parse_response(' \r\n``` JSON \r\n {"ñ":"sí"} \r\n``` \r\n')
        self.assertTrue(parsed['accepted']);self.assertEqual(parsed['markdown_block_count'],1)
        self.assertFalse(parsed['content_outside_block'])

    def test_additional_text_multiple_blocks_and_incomplete_json_rejected(self):
        for raw in ('Explanation\n```json\n{}\n```','```json\n{}\n```\nDone',
                    '```json\n{}\n```\n```json\n{}\n```','```json\n{"x":\n```',
                    '{} {}','```python\n{}\n```','```\n{}\n```'):
            self.assertFalse(parse_response(raw)['accepted'],raw)

    def test_duplicate_keys_nonstandard_constants_and_nonobjects_rejected(self):
        for raw in ('{"a":1,"a":2}','{"x":{"a":1,"a":2}}','{"x":NaN}',
                    '{"x":Infinity}','{"x":-Infinity}','{"x":1e309}',
                    '[]','null','true','2','{"x":"\\ud800"}'):
            self.assertFalse(parse_response(raw)['accepted'],raw)

    def test_schema_incompatible_fields_are_not_deleted(self):
        value={'result':{'status':'abstention','reason':'missing','claims':[]}}
        parsed=parse_response(json.dumps(value),schema=TRANSPORT_SCHEMA)
        self.assertTrue(parsed['inner_object_valid']);self.assertFalse(parsed['schema_valid'])
        self.assertFalse(parsed['accepted']);self.assertEqual(parsed['object'],value)

    def test_semantically_wrong_but_structural_data_does_not_get_approved(self):
        _,value=fixture();value['result']['claims'][0]['text_es']='Siempre se aplica cualquier técnica.'
        parsed=parse_response(json.dumps(value),schema=TRANSPORT_SCHEMA)
        self.assertTrue(parsed['accepted']);self.assertIsNone(parsed['semantic_validity']);self.assertFalse(parsed['release_allowed'])

    def test_archive_extraction_is_read_only_and_keeps_official_scores(self):
        root=Path(__file__).resolve().parents[1]
        paths=list((root/'data/experimentos/multimodel_benchmark_20261206_000646_final/results').glob('*.json'))
        self.assertEqual(len(paths),17)
        for p in paths:
            before=p.read_bytes();row=json.loads(before)
            parsed=parse_response(row['record']['raw_text'])
            self.assertFalse(parsed['strict_original_object_valid']);self.assertTrue(parsed['inner_object_valid'])
            self.assertFalse(row['evaluation']['json_valid']);self.assertEqual(before,p.read_bytes())


class StructuredAdapterTests(unittest.TestCase):
    def test_sdk_accepts_all_four_shapes_locally_and_reference_is_unchanged(self):
        c,_=fixture();shape=get_session().get_service_model('bedrock-runtime').operation_model('Converse').input_shape
        for model,mode in MODES:validate_parameters(build_request(c,model,mode),shape)
        self.assertEqual(TRANSPORT_SCHEMA['properties']['result'],REFERENCE_SCHEMA)
        with self.assertRaises(ValueError):build_request(c,'nova2','native_json')
        with self.assertRaises(ValueError):build_request(c,'nova2','strict_tool')

    def test_tool_object_is_not_executed_or_mutated(self):
        case,value=fixture();response={'stopReason':'tool_use','output':{'message':{'content':[
            {'text':'Commentary retained, not an answer.'},{'toolUse':{'name':TOOL,'input':value}}]}}}
        original=copy.deepcopy(response);r=decode(response,'tool',case)
        self.assertTrue(r['transport_valid']);self.assertTrue(r['contract_compliant'])
        self.assertEqual(r['payload_envelope'],value);self.assertEqual(response,original)
        self.assertFalse(r['payload_fields_changed']);self.assertFalse(r['release_allowed'])

    def test_tool_strings_multiple_calls_wrong_name_and_stop_rejected(self):
        case,value=fixture();valid={'stopReason':'tool_use','output':{'message':{'content':[{'toolUse':{'name':TOOL,'input':value}}]}}}
        wrong=copy.deepcopy(valid);wrong['output']['message']['content'][0]['toolUse']['input']=json.dumps(value)
        multiple=copy.deepcopy(valid);multiple['output']['message']['content']*=2
        badname=copy.deepcopy(valid);badname['output']['message']['content'][0]['toolUse']['name']='other'
        for r in (wrong,multiple,badname,{**valid,'stopReason':'max_tokens'}):self.assertFalse(decode(r,'tool',case)['transport_valid'])

    def test_native_fences_do_not_count_as_native_validity(self):
        case,value=fixture();raw=json.dumps(value)
        def response(text):return {'stopReason':'end_turn','output':{'message':{'content':[{'text':text}]}}}
        self.assertTrue(decode(response(raw),'native_json',case)['contract_compliant'])
        bad=decode(response('```json\n'+raw+'\n```'),'native_json',case)
        self.assertFalse(bad['transport_valid']);self.assertTrue(bad['text_parse']['inner_object_valid'])


class MicroRunnerTests(unittest.TestCase):
    def test_prepare_dry_run_and_no_authorization_never_create_client(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with patch.object(micro,'OUT',p),patch('boto3.client') as client:
                m=micro.prepare(p/'run');result=micro.dry_run(p/'run')
                self.assertEqual(result['requests'],24);self.assertLessEqual(result['reserve_total_usd'],.5)
                self.assertEqual(sum(c['expected_status']=='answer' for c in micro.cases()),3)
                self.assertEqual({j['case_id'] for j in m['jobs']},{'M01','M02','M03','M04','M05','M06'})
                with self.assertRaises(PermissionError):micro.execute(p/'run',None)
                client.assert_not_called();self.assertFalse((p/'budget.jsonl').exists())

    def setup_job(self,p):
        m=micro.prepare(p/'run');job=m['jobs'][0]
        a={'authorized':True,'authorization_text':'MOCK FIXTURE ONLY','manifest_sha256':digest(m),
           'allowed_arms':[job['arm']],'max_new_calls':6,'max_reserves_usd':.5}
        return m,job,a

    def test_ledger_cache_and_no_retry_after_transport_failure(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);m,job,a=self.setup_job(p);client=Mock()
            client.converse.return_value={'output':{'message':{'content':[]}},'usage':{'inputTokens':20,'outputTokens':10},'stopReason':'end_turn'}
            with patch.object(micro,'OUT',p):
                micro.call(p,m,a,job,client_factory=lambda:client);micro.call(p,m,a,job,client_factory=lambda:client)
                self.assertEqual(client.converse.call_count,1)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);m,job,a=self.setup_job(p);client=Mock();client.converse.side_effect=TimeoutError()
            with patch.object(micro,'OUT',p):
                self.assertEqual(micro.call(p,m,a,job,client_factory=lambda:client)['event'],'failed')
                with self.assertRaises(RuntimeError):micro.call(p,m,a,job,client_factory=lambda:client)
                self.assertEqual(client.converse.call_count,1)

    def test_budget_and_changed_manifest_block_before_inference(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);m,job,a=self.setup_job(p);a['max_reserves_usd']=.0000001;client=Mock()
            with patch.object(micro,'OUT',p):
                with self.assertRaises(RuntimeError):micro.call(p,m,a,job,client_factory=client)
                client.assert_not_called()
            c=json.loads((p/'run/micro_dataset.json').read_text());c['cases'][0]['question']='changed'
            (p/'run/micro_dataset.json').write_text(json.dumps(c))
            with self.assertRaises(ValueError):micro.verify(p/'run')
