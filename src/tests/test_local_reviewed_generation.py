import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from run_local_reviewed_generation import execute


class LocalReviewedTests(unittest.TestCase):
    def test_default_does_not_infer(self):
        transport=Mock();report=execute(transport=transport)
        self.assertEqual(report['local_inferences'],0);self.assertEqual(report['aws_calls'],0)
        transport.assert_not_called()

    def test_timeout_reserved_before_call_and_no_retries(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            def timeout(payload):
                self.assertIn('attempt_reserved',(out/'local_generation_attempts.jsonl').read_text())
                self.assertEqual(payload['options']['num_ctx'],8192)
                self.assertNotIn('human_status',payload['messages'][1]['content'])
                raise TimeoutError()
            transport=Mock(side_effect=timeout)
            report=execute(execute=True,output=out,transport=transport)
            self.assertEqual(report['attempts'],1);self.assertEqual(transport.call_count,1)
            self.assertFalse(report['release_allowed'])
            with self.assertRaises(FileExistsError):execute(execute=True,output=out,transport=transport)

    def test_valid_contract_does_not_mean_correct_human_state(self):
        response={'done_reason':'stop','message':{'content':json.dumps({'status':'abstention','language':'es',
            'claims':[],'abstention_reason':'Synthetic fixture'})}}
        with tempfile.TemporaryDirectory() as d:
            report=execute(execute=True,output=Path(d),transport=Mock(return_value=response))
            self.assertEqual(report['structurally_valid'],13)
            self.assertEqual(report['status_agreement_schema_aligned_only'],3)
            self.assertFalse(report['release_allowed'])
            self.assertEqual(report['human_output_reviews'],0)


if __name__=='__main__':unittest.main()
