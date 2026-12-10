import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from evaluate_human_references import consolidate,input_digest,match_exact,read_archive,run,PACKET,ARCHIVE


def fixture(status='A'):
    c={'id':'T1','question':'Pregunta ficticia','passages':[{'ref':'F1','text':'Texto ficticio','source':'fixture','page':1}]}
    c['review_input_sha256']=input_digest(c)
    r={'id':'T1','status':status,'review_input_sha256':c['review_input_sha256'],'reviewer':'fixture'}
    return {'cases':[c]},{'cases':[r]}


class HumanReferenceTests(unittest.TestCase):
    def test_hash_binds_question_text_and_metadata(self):
        for field in ('question','text','page'):
            m,a=fixture()
            if field=='question':m['cases'][0][field]+=' cambiado'
            else:m['cases'][0]['passages'][0][field]='cambiado'
            with self.assertRaises(ValueError):consolidate(m,a)

    def test_pending_scope_and_partial_are_not_binary_truth(self):
        m,a=fixture('P');self.assertFalse(consolidate(m,a)['cases'][0]['binary_eligible'])
        a['cases'][0]['status']='A';a['cases'][0]['scope_ambiguity_to_resolve_before_binary_scoring']=True
        self.assertFalse(consolidate(m,a)['cases'][0]['binary_eligible'])

    def test_context_label_is_not_release_or_second_pass_approval(self):
        m,a=fixture();r=consolidate(m,a)
        self.assertTrue(r['cases'][0]['expected_sufficient'])
        self.assertFalse(r['cases'][0]['clinical_release_allowed'])
        self.assertEqual(r['human_second_passes_complete'],0)

    def test_same_question_with_other_context_does_not_match(self):
        m,a=fixture();ref=consolidate(m,a)['cases'][0];other=copy.deepcopy(m['cases'][0])
        other['passages'][0]['text']='Otro texto'
        self.assertIsNone(match_exact(ref,[other]))
        with self.assertRaises(ValueError):match_exact(ref,[m['cases'][0],m['cases'][0]])

    def test_archived_prediction_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'X_suite.json').write_text(json.dumps({'cases':[{'id':'one'}]}))
            (p/'X_results.jsonl').write_text(json.dumps({'id':'one','prediction':{'status':'sufficient'}})+'\n')
            (p/'budget.jsonl').write_text(json.dumps({'event':'completed','phase':'X','case_id':'one','suite_sha256':'invalid','payload':{'status':'unknown'}})+'\n')
            with self.assertRaises(ValueError):read_archive(p,'X')

    def test_local_evaluation_never_constructs_aws_client(self):
        with tempfile.TemporaryDirectory() as d,patch('boto3.client') as client:
            report=run(PACKET,ARCHIVE,Path(d));client.assert_not_called()
            self.assertEqual(report['eligible'],13)
            self.assertEqual(report['human_status_counts'],{'A':10,'I':2,'F':1})
            self.assertEqual(report['methods']['nova_archived']['available_cases'],3)
            self.assertFalse(report['methods']['nova_archived']['negative_reference_performance_evaluable'])
            self.assertEqual(report['generation']['P2_generation']['structurally_valid'],2)
            self.assertIsNone(report['generation']['P2_generation']['human_semantic_metrics'])


if __name__=='__main__':unittest.main()
