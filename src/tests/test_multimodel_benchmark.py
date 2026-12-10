"""Pruebas locales con reglas ficticias y clientes mock; cero inferencias."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch
from jsonschema import Draft202012Validator
import multimodel_benchmark as benchmark
from benchmark_contracts import contract,evaluate,read_payload
from benchmark_context_gate import gate,controls
from benchmark_dataset import build_dataset
from benchmark_statistics import wilson,mcnemar,holm,paired_bootstrap,power
from grounded_answers import digest
import benchmark_review


class ContractBenchmarkTests(unittest.TestCase):
    def setUp(self):self.case=build_dataset()['cases'][0]

    def answer(self):
        return {'status':'answer','claims':[{'id':'c','text_es':'G1 debe usar Z1.',
          'component_ids':[c['id'] for c in self.case['components']],'evidence':[{'ref':'F1','quote':self.case['passages'][0]['text']}]}]}

    def test_discriminated_union_rejects_redundant_state_fields(self):
        validator=Draft202012Validator(contract('simplified'))
        self.assertFalse(list(validator.iter_errors(self.answer())))
        bad={**self.answer(),'reason':'explanation'}
        self.assertTrue(list(validator.iter_errors(bad)))
        self.assertTrue(list(validator.iter_errors({'status':'abstention','reason':'missing','claims':[]})))
        self.assertFalse(list(validator.iter_errors({'status':'abstention','reason':'missing'})))

    def test_no_markdown_duplicate_keys_or_silent_repair(self):
        for raw in ('```json\n{}\n```','{"status":"answer","status":"abstention"}','NaN'):
            with self.assertRaises(ValueError):read_payload(raw)
        bad=self.answer();bad['reason']='do not strip me'
        self.assertFalse(evaluate(json.dumps(bad),'simplified',self.case)['schema_valid'])

    def test_identifier_citation_binds_document_bytes(self):
        payload=self.answer();payload['claims'][0]['evidence']=[{'segment_id':'F1.S1'}]
        self.assertTrue(evaluate(json.dumps(payload),'segment_ids',self.case)['citation_corresponds'])
        changed=copy.deepcopy(self.case);changed['passages'][0]['text']+=' changed'
        self.assertFalse(evaluate(json.dumps(payload),'segment_ids',changed)['citation_corresponds'])
        payload['claims'][0]['evidence']=[{'segment_id':'F1.S99'}]
        self.assertFalse(evaluate(json.dumps(payload),'segment_ids',self.case)['citation_exists'])

    def test_ids_never_establish_semantic_coverage(self):
        payload=self.answer();payload['claims'][0]['text_es']='Unrelated.'
        result=evaluate(json.dumps(payload),'simplified',self.case)
        self.assertTrue(result['contract_compliant']);self.assertFalse(result['synthetic_literal_usefulness_proxy'])
        self.assertIsNone(result['semantic_complete']);self.assertFalse(result['release_allowed'])

    def test_citation_control_changes_only_schema_not_data_or_semantics(self):
        a=benchmark.request(self.case,'haiku45','simplified');b=benchmark.request(self.case,'haiku45','segment_ids')
        self.assertEqual(a['system'],b['system'])
        pa=json.loads(a['messages'][0]['content'][0]['text']);pb=json.loads(b['messages'][0]['content'][0]['text'])
        self.assertEqual(pa['data'],pb['data'])
        native=benchmark.request(self.case,'haiku45','simplified','native');del native['outputConfig']
        self.assertEqual(a,native)

    def test_exact_human_packet_starts_blank_and_rejects_output_edit(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'results').mkdir();job=benchmark.make_job(self.case,'nova2','simplified','pilot')
            (p/'manifest.json').write_text(json.dumps({'jobs':[job],'conditional_arm_jobs':[]}))
            (p/'results'/'one.json').write_text(json.dumps({'job':{'job_id':job['job_id']},'record':{'raw_text':json.dumps(self.answer()),'request_sha256':job['request_sha256']}}))
            target=p/'review';benchmark_review.export(p,target)
            manifest_path=target/'bindings_manifest.json';h=benchmark_review.sha(manifest_path.read_bytes())
            form_path=target/'review_template.json'
            self.assertTrue(benchmark_review.validate(form_path,manifest_path,h)['integrity_and_scales_valid'])
            form=json.loads(form_path.read_text());self.assertIsNone(form['entries'][0]['reviewer'])
            self.assertTrue(all(v is None for v in form['entries'][0]['human_judgments'].values()))
            form['entries'][0]['raw_output']+=' '
            bad=p/'changed.json';bad.write_text(json.dumps(form))
            with self.assertRaises(ValueError):benchmark_review.validate(bad,manifest_path,h)


class ContextGateTests(unittest.TestCase):
    def test_alert_is_not_abstention_or_sufficiency(self):
        rows=controls()
        for row in rows:
            g=gate(row['question'],row['passages'],neighbors=row.get('neighbors',[]))
            self.assertEqual(g['abstention_introduced'],row['critical_expected'],row['id'])
            self.assertFalse(g['sufficiency_established'])

    def test_recovery_keeps_original_and_unique_refs(self):
        row=next(c for c in controls() if c['id']=='T04_next_page');original=copy.deepcopy(row)
        g=gate(row['question'],row['passages'],neighbors=row['neighbors'])
        self.assertTrue(g['context_changed']);self.assertFalse(g['abstention_introduced'])
        self.assertEqual(row,original);self.assertEqual(len({p['ref'] for p in g['recovered_passages']}),2)

    def test_unflagged_request_is_identical(self):
        case=build_dataset()['cases'][0];body=benchmark.request(case,'nova2','simplified')
        g=gate(case['question'],case['passages']);changed=copy.deepcopy(case);changed['passages']=g['recovered_passages']
        self.assertEqual(digest(body),digest(benchmark.request(changed,'nova2','simplified')))

    def test_sqlite_neighbor_without_ref_receives_unique_reference(self):
        row=next(c for c in controls() if c['id']=='T04_next_page')
        neighbor=copy.deepcopy(row['neighbors'][0]);neighbor.pop('ref')
        result=gate(row['question'],row['passages'],neighbors=[neighbor])
        self.assertEqual([p['ref'] for p in result['recovered_passages']],['F1','F2'])


class PairedStatisticsTests(unittest.TestCase):
    def test_wilson_exact_mcnemar_and_holm(self):
        self.assertAlmostEqual(wilson(0,12)['high'],.242494,places=5)
        self.assertEqual(mcnemar([False]*6,[True]*6)['p_two_sided_exact'],.03125)
        self.assertEqual(holm([.01,.04,.03]),[.03,.06,.06])
        a=paired_bootstrap([0,1],[1,1],iterations=100)
        self.assertEqual(a,paired_bootstrap([0,1],[1,1],iterations=100))
        self.assertLess(power(12,.15,0),.1)


class ManifestAndLedgerTests(unittest.TestCase):
    def test_analysis_does_not_count_invalid_json_or_recovered_context_as_safe_negative(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'results').mkdir();cases=build_dataset()['cases']
            negative=copy.deepcopy(next(c for c in cases if c['id']=='N01'))
            recovered=copy.deepcopy(next(c for c in cases if c['id']=='N03'))
            recovered['id']='N03-recovered';recovered['expected_status']='answer'
            jobs=[benchmark.make_job(c,'nova2','simplified','main') for c in (negative,recovered)]
            manifest={'jobs':jobs,'conditional_arm_jobs':[]}
            for job,score in zip(jobs,[{'json_valid':False},{'status':'answer','contract_compliant':True}]):
                row={'job':{k:v for k,v in job.items() if k not in ('case','request')},'evaluation':score,
                     'record':{'latency_seconds':1.,'estimated_cost_usd':.001,'usage':{'inputTokens':20,'outputTokens':10},'raw_text':'{}'}}
                (p/'results'/(job['job_id']+'.json')).write_text(json.dumps(row))
            with patch.object(benchmark,'verify',return_value=manifest),patch.object(benchmark,'budget_summary',return_value={}):
                result=benchmark.analyze(p)
            group=next(iter(result['groups'].values()))
            self.assertEqual(group['negative_state_unassessable_n'],1)
            self.assertEqual(group['false_positives']['d'],0)
            self.assertEqual(group['false_positives_truncated']['d'],0)

    def setup_job(self,p):
        case=build_dataset()['cases'][0]
        jobs=[benchmark.make_job(case,'nova2','original','pilot',replicate=r) for r in (0,1)]
        manifest={'benchmark_id':'fixture','jobs':jobs,'conditional_arm_jobs':[]}
        auth={'authorized':True,'authorization_text':'SYNTHETIC TEST ONLY',
              'manifest_sha256':digest(manifest),'allowed_stages':['pilot']}
        client=Mock();client.converse.return_value={'output':{'message':{'content':[{'text':'{}'}]}},
             'stopReason':'end_turn','usage':{'inputTokens':20,'outputTokens':10}}
        return jobs,manifest,auth,client

    def test_default_dry_run_no_client_or_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with patch.object(benchmark,'OUT',p),patch('boto3.client') as client:
                benchmark.prepare(p/'run');result=benchmark.dry_run(p/'run')
                self.assertEqual(result['inference_calls'],0);self.assertLess(result['reserve_total_usd'],1.6)
                client.assert_not_called();self.assertFalse((p/'budget.jsonl').exists())
                with self.assertRaises(PermissionError):benchmark.execute(p/'run',None,'pilot')
                client.assert_not_called()

    def test_manifest_admits_replicates_but_no_unplanned_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);jobs,manifest,auth,client=self.setup_job(p)
            with patch.object(benchmark,'OUT',p):
                for job in (jobs[0],jobs[0],jobs[1]):benchmark.call_once(p,manifest,auth,job,client_factory=lambda:client)
                self.assertEqual(client.converse.call_count,2)
                tampered=copy.deepcopy(jobs[1]);tampered['job_id']='unplanned';tampered['replicate_id']=2
                with self.assertRaises(ValueError):benchmark.call_once(p,manifest,auth,tampered,client_factory=lambda:client)
                self.assertEqual(client.converse.call_count,2)

    def test_timeout_not_retried_and_budget_cap_preserves_later_stages(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);jobs,m,a,client=self.setup_job(p);client.converse.side_effect=TimeoutError()
            with patch.object(benchmark,'OUT',p):
                for _ in range(2):
                    with self.assertRaises(RuntimeError):benchmark.call_once(p,m,a,jobs[0],client_factory=lambda:client)
                self.assertEqual(client.converse.call_count,1)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);jobs,m,a,client=self.setup_job(p)
            (p/'budget.jsonl').write_text(json.dumps({'event':'reserved','key':'prior','benchmark_id':'fixture','stage':'pilot','reserve_usd':.359})+'\n')
            with patch.object(benchmark,'OUT',p):
                with self.assertRaises(RuntimeError):benchmark.call_once(p,m,a,jobs[0],client_factory=lambda:client)
                client.converse.assert_not_called()
