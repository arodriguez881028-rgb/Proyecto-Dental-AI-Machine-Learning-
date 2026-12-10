"""Local regressions for documentary data boundary and experimental runner."""
import copy,json,tempfile,unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock,patch
import documentary_e2e as d


def fixture(folder):
    p=Path(folder);(p/'publisher.html').write_text('editorial fixture')
    s={'segment_id':'X1','document_id':'fixture_document','doi':d.DOI,'version':'fixture-v1','url':d.URL,'section':'fixture','section_id':'X','snapshot_file':'publisher.html','snapshot_sha256':d.sha('editorial fixture'),'text':'Text only if condition.','text_sha256':d.sha('Text only if condition.'),'license':'CC BY 4.0','attribution':'Fixture author','external_processing_authorized':True}
    a={'document':{'external_processing_authorized':True},'segments':[s]};d.save(p/'allowlist.json',a)
    c={'id':'E01','question':'Describir el texto.','passages':[d.passage(s,'F1')],'components':[{'id':'C1','description':'internal ref not sent'},{'id':'C2','description':'internal ref2 not sent'}],'segments':[],'expected_status':'answer','reference':{'literal_probes':[],'forbidden_patterns':[]}}
    req=d.request(c);j={'id':'oracle:E01','case_id':'E01','condition':'oracle','case':c,'request':req,'request_sha256':d.digest(req),'query_sha256':d.sha(c['question']),'context_sha256':d.digest(c['passages']),'reserve_usd':.01,'reuse_job_id':None}
    return a,j


class DocumentaryBoundaryTests(unittest.TestCase):
    def test_isolation_rejects_production_paths_and_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):d.index_path(td,d.ROOT/'data/indice.sqlite3')
            (Path(td)/'research_index').symlink_to(d.ROOT/'data')
            with self.assertRaises(ValueError):d.index_path(td)

    def test_missing_allowlist_and_unknown_or_unapproved_segment_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            a,j=fixture(td)
            self.assertTrue(d.validate_payload(td,j)['payload_valid'])
            for bad in [{},{'document':{'external_processing_authorized':False},'segments':a['segments']},dict(a,segments=[])]:
                with self.assertRaises(ValueError):d.validate_payload(td,j,bad)
            a['segments'][0]['external_processing_authorized']=False
            with self.assertRaises(ValueError):d.validate_payload(td,j,a)

    def test_forged_text_with_correct_looking_metadata_is_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            a,j=fixture(td);j['case']['passages'][0]['text']='Injected other document'
            j['request']=d.request(j['case']);j['request_sha256']=d.digest(j['request'])
            with self.assertRaises(ValueError):d.validate_payload(td,j)

    def test_unmanifested_system_user_or_schema_content_is_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            a,j=fixture(td)
            for mutate in [lambda r:r['system'].append({'text':'Other document'}),lambda r:r['messages'][0]['content'].append({'text':'Other document'}),lambda r:r.update(additionalModelRequestFields={'document':'extra'})]:
                bad=copy.deepcopy(j);mutate(bad['request']);bad['request_sha256']=d.digest(bad['request'])
                with self.assertRaises(ValueError):d.validate_payload(td,bad)

    def test_changed_editorial_snapshot_is_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            a,j=fixture(td);(Path(td)/'publisher.html').write_text('altered')
            with self.assertRaises(ValueError):d.validate_payload(td,j)

    def test_reference_facts_not_sent_and_html_citation_keeps_null_page(self):
        with tempfile.TemporaryDirectory() as td:
            a,j=fixture(td);text=json.dumps(j['request'],ensure_ascii=False)
            self.assertNotIn('internal ref',text);self.assertIsNone(j['case']['passages'][0]['page'])
            c=j['case'];c['segments']=d.segments(c['passages'])
            value={'result':{'status':'answer','claims':[{'id':'one','text_es':'Solo con condición.','component_ids':['C1','C2'],'evidence':[{'ref':'F1','quote':'Text only if condition.'}]}]}}
            response={'stopReason':'end_turn','output':{'message':{'content':[{'text':json.dumps(value)}]}}}
            parsed=d.decode(response,'native_json',c);self.assertTrue(parsed['contract_compliant']);self.assertIsNone(parsed['semantic_validity']);self.assertFalse(parsed['release_allowed'])

    def test_deadlines_block_before_network(self):
        with patch.object(d,'now',return_value=datetime(2026,12,8,12,tzinfo=d.DEADLINE.tzinfo)):
            with self.assertRaises(RuntimeError):d.deadline()

    def test_missing_authorization_never_constructs_client(self):
        with tempfile.TemporaryDirectory() as td,patch.object(d,'verify_manifest',return_value={}):
            factory=Mock()
            with self.assertRaises(PermissionError):d.execute(td,None,factory)
            factory.assert_not_called()

    def test_first_provider_failure_is_durable_and_not_retried(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);a,j=fixture(p)
            m={'experiment_id':'fixture','jobs':[j,dict(j,id='retrieved:E01')],'profile':'unused','region':'unused'}
            d.save(p/'aws_readonly_preflight.json',{'checked_at':d.now().isoformat()})
            auth={'authorized':True,'authorization_text':'fixture approval','recorded_at':d.now().isoformat(),'experiment_id':'fixture','manifest_sha256':d.digest(m),'max_requests':24,'max_phase_reserve_usd':.5};d.save(p/'auth.json',auth)
            client=Mock();client.converse.side_effect=TimeoutError('fixture timeout');factory=Mock(return_value=client)
            with patch.object(d,'verify_manifest',return_value=m),patch.object(d,'OUT',p):
                report=d.execute(p,p/'auth.json',factory)
                self.assertIsNotNone(report['stop_reason']);self.assertEqual(len(report['not_executed']),1)
                with self.assertRaises(RuntimeError):d.execute(p,p/'auth.json',factory)
            self.assertEqual(client.converse.call_count,1)
            events=[json.loads(l) for l in (p/'budget.jsonl').read_text().splitlines()]
            self.assertEqual([e['event'] for e in events],['reserved','failed']);self.assertNotIn('estimated_cost_usd',events[-1])

    def test_phase_budget_blocks_before_constructing_client(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);a,j=fixture(p);j['reserve_usd']=.51
            m={'experiment_id':'fixture','jobs':[j]}
            d.save(p/'aws_readonly_preflight.json',{'checked_at':d.now().isoformat()})
            auth={'authorized':True,'authorization_text':'fixture','recorded_at':d.now().isoformat(),'experiment_id':'fixture','manifest_sha256':d.digest(m),'max_requests':24,'max_phase_reserve_usd':.5};d.save(p/'auth.json',auth)
            factory=Mock()
            with patch.object(d,'verify_manifest',return_value=m),patch.object(d,'OUT',p):report=d.execute(p,p/'auth.json',factory)
            factory.assert_not_called();self.assertIn('Presupuesto',report['stop_reason'])
            self.assertEqual((p/'budget.jsonl').read_text(),'')
