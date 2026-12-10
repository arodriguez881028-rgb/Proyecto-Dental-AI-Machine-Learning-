"""Synthetic local regressions: ID boundary, exact resolution and unchanged validators."""
import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch
import evidence_id_experiment as e
from documentary_e2e import passage


def fixture(folder,label='a'):
    p=Path(folder);(p/'publisher.html').write_text('Synthetic snapshot')
    ss=[]
    for i,text in enumerate(['Fixture group uses technique only if condition.','Irrelevant fixture economics.','Fixture group must not use another technique.'],1):
        ss.append({'segment_id':label+str(i),'text':text,'text_sha256':e.sha(text),'document_id':'fictional_fixture','doi':'fictional','url':'https://example.invalid/fixture','section':'synthetic','section_id':'X','version':'fixture-v1','snapshot_file':'publisher.html','snapshot_sha256':e.sha('Synthetic snapshot'),'license':'synthetic','attribution':'Fixture','external_processing_authorized':True})
    a={'document':{'external_processing_authorized':True},'segments':ss}
    mapping={'entries':{eid:passage(s,f'F{i}') for i,(eid,s) in enumerate(zip(e.EIDS,ss),1)}}
    c={'id':'fixture','question':'Describir condición y negación '+label,'public_components':[{'id':'C1','description':'Indicar condición.'},{'id':'C2','description':'Indicar negación.'}],'expected_status':'answer'}
    req=e.build_request(c,mapping);mapping['request_sha256']=e.digest(req)
    job={'id':'fixture','case':c,'mapping':mapping,'request':req,'request_sha256':e.digest(req),'mapping_sha256':e.digest(mapping)}
    value={'result':{'status':'answer','claims':[{'id':'c1','text_es':'Solo con condición y sin la alternativa indicada.','component_ids':['C1','C2'],'evidence_ids':['E001','E003']}]}}
    return a,job,value


class EvidenceIDTests(unittest.TestCase):
    def test_exact_resolution_passes_unchanged_validators_without_release(self):
        with tempfile.TemporaryDirectory() as td:
            a,j,v=fixture(td);before=copy.deepcopy(v);r=e.resolve(v,j,allowlist=a,source_folder=td)
            self.assertEqual(v,before);self.assertEqual(r['model_generated_unchanged'],before)
            self.assertTrue(r['documental_contract_valid']);self.assertTrue(r['existing_production_structure_audit']['structurally_valid'])
            self.assertFalse(r['existing_production_release_gate']['release_allowed']);self.assertFalse(r['release_allowed']);self.assertIsNone(r['semantic_support'])
            for b in r['backend_bindings']:self.assertEqual(b['resolved_passage']['text'],j['mapping']['entries'][b['evidence_id']]['text'])

    def test_invalid_or_duplicate_ids_fail_including_cross_claim_repeats(self):
        with tempfile.TemporaryDirectory() as td:
            a,j,v=fixture(td)
            for ids in [['E999'],['E001','E001'],[]]:
                b=copy.deepcopy(v);b['result']['claims'][0]['evidence_ids']=ids
                with self.assertRaises(ValueError):e.resolve(b,j,allowlist=a,source_folder=td)
            b=copy.deepcopy(v);b['result']['claims'].append(dict(copy.deepcopy(b['result']['claims'][0]),id='c2'))
            with self.assertRaises(ValueError):e.resolve(b,j,allowlist=a,source_folder=td)

    def test_same_neutral_id_from_other_request_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            a,j,v=fixture(td);a2,j2,v2=fixture(td,'other')
            bad=copy.deepcopy(j);bad['mapping']=j2['mapping'];bad['mapping_sha256']=j2['mapping_sha256']
            with self.assertRaises(ValueError):e.resolve(v,bad,allowlist={'document':a['document'],'segments':a['segments']+a2['segments']},source_folder=td)

    def test_altered_content_metadata_and_editorial_snapshot_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            a,j,v=fixture(td)
            for key,changed in [('text','Injected text'),('metadata',{})]:
                b=copy.deepcopy(j);b['mapping']['entries']['E001'][key]=changed;b['mapping_sha256']=e.digest(b['mapping'])
                with self.assertRaises(ValueError):e.resolve(v,b,allowlist=a,source_folder=td)
            (Path(td)/'publisher.html').write_text('Changed snapshot')
            with self.assertRaises(ValueError):e.resolve(v,j,allowlist=a,source_folder=td)

    def test_payload_extra_document_or_changed_schema_is_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            a,j,v=fixture(td);j['request']['messages'][0]['content'].append({'text':'Other document'});j['request_sha256']=e.digest(j['request']);j['mapping']['request_sha256']=j['request_sha256'];j['mapping_sha256']=e.digest(j['mapping'])
            with self.assertRaises(ValueError):e.resolve(v,j,allowlist=a,source_folder=td)

    def test_abstention_has_zero_claims_and_evidence_and_no_filled_default(self):
        with tempfile.TemporaryDirectory() as td:
            a,j,v=fixture(td);v={'result':{'status':'abstention','reason':'Falta información.'}};r=e.resolve(v,j,allowlist=a,source_folder=td)
            self.assertEqual(r['backend_resolved_spans']['claims'],[]);self.assertEqual(r['backend_bindings'],[]);self.assertNotIn('claims',r['model_generated_unchanged']['result'])
            for key in ['claims','evidence_ids']:
                b=copy.deepcopy(v);b['result'][key]=[]
                with self.assertRaises(ValueError):e.resolve(b,j,allowlist=a,source_folder=td)

    def test_valid_but_irrelevant_id_does_not_prove_semantic_support(self):
        with tempfile.TemporaryDirectory() as td:
            a,j,v=fixture(td);v['result']['claims'][0]['evidence_ids']=['E002']
            r=e.resolve(v,j,allowlist=a,source_folder=td)
            self.assertTrue(r['documental_contract_valid']);self.assertIsNone(r['semantic_support']);self.assertFalse(r['release_allowed'])

    def test_schema_metadata_fields_and_reconstructed_doi_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            a,j,v=fixture(td);b=copy.deepcopy(v);b['result']['claims'][0]['quote']='invented'
            with self.assertRaises(ValueError):e.resolve(b,j,allowlist=a,source_folder=td)
            b=copy.deepcopy(v);b['result']['claims'][0]['text_es']='Según DOI 10.1007/fake.'
            with self.assertRaises(ValueError):e.resolve(b,j,allowlist=a,source_folder=td)

    def test_native_fence_is_not_counted_and_unknown_keys_not_removed(self):
        with tempfile.TemporaryDirectory() as td:
            a,j,v=fixture(td);body=json.dumps(v)
            response={'stopReason':'end_turn','output':{'message':{'content':[{'text':'```json\n'+body+'\n```'}]}}}
            r=e.decode(response,j,allowlist=a,source_folder=td);self.assertFalse(r['structural_valid']);self.assertFalse(r['documental_contract_valid'])

    def test_empty_claims_duplicate_claim_ids_and_duplicate_components_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            a,j,v=fixture(td)
            b=copy.deepcopy(v);b['result']['claims']=[]
            with self.assertRaises(ValueError):e.resolve(b,j,allowlist=a,source_folder=td)
            b=copy.deepcopy(v);b['result']['claims'][0]['component_ids']=['C1','C1']
            with self.assertRaises(ValueError):e.resolve(b,j,allowlist=a,source_folder=td)
            b=copy.deepcopy(v);b['result']['claims'].append(dict(copy.deepcopy(b['result']['claims'][0]),evidence_ids=['E002']))
            with self.assertRaises(ValueError):e.resolve(b,j,allowlist=a,source_folder=td)

    def test_no_authorization_never_constructs_client(self):
        with tempfile.TemporaryDirectory() as td,patch.object(e,'verify',return_value=({},{})):
            factory=Mock()
            with self.assertRaises(PermissionError):e.execute(td,None,factory)
            factory.assert_not_called()

    def test_first_provider_failure_stops_and_cannot_be_retried(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);a,j,v=fixture(p);j['query_sha256']=e.sha(j['case']['question']);j['reserve_usd']=.01;j['case']['reference']={'authority':'fixture'}
            m={'experiment_id':'fixture','jobs':[j,dict(j,id='next')]}
            e.save(p/'aws_readonly_preflight.json',{'checked_at':e.now().isoformat()})
            auth={'authorized':True,'authorization_text':'fixture','recorded_at':e.now().isoformat(),'experiment_id':'fixture','manifest_sha256':e.digest(m),'max_new_calls':6,'max_reserves_usd':.25};e.save(p/'auth.json',auth)
            client=Mock();client.converse.side_effect=TimeoutError('fixture');factory=Mock(return_value=client)
            with patch.object(e,'verify',return_value=(m,a)),patch.object(e,'SOURCE',p),patch.object(e,'OUT',p):
                result=e.execute(p,p/'auth.json',factory)
                self.assertIsNotNone(result['stop_reason']);self.assertEqual(result['not_executed'],['next'])
                with self.assertRaises(RuntimeError):e.execute(p,p/'auth.json',factory)
            self.assertEqual(client.converse.call_count,1)
            events=[json.loads(l) for l in (p/'budget.jsonl').read_text().splitlines()]
            self.assertEqual([x['event'] for x in events],['reserved','failed']);self.assertNotIn('estimated_cost_usd',events[-1])

    def test_phase_budget_block_happens_before_client_or_reservation(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);a,j,v=fixture(p);j['reserve_usd']=.26;m={'experiment_id':'fixture','jobs':[j]}
            e.save(p/'aws_readonly_preflight.json',{'checked_at':e.now().isoformat()})
            auth={'authorized':True,'authorization_text':'fixture','recorded_at':e.now().isoformat(),'experiment_id':'fixture','manifest_sha256':e.digest(m),'max_new_calls':6,'max_reserves_usd':.25};e.save(p/'auth.json',auth)
            factory=Mock()
            with patch.object(e,'verify',return_value=(m,a)),patch.object(e,'SOURCE',p),patch.object(e,'OUT',p):report=e.execute(p,p/'auth.json',factory)
            factory.assert_not_called();self.assertIn('presupuesto',report['stop_reason']);self.assertEqual((p/'budget.jsonl').read_text(),'')
