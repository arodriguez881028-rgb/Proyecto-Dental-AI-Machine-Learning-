import json,shutil,tempfile,unittest
from datetime import datetime,timezone
from pathlib import Path
from unittest.mock import Mock
from run_generator_pilot import execute_synthetic_pilot,PILOT


class PilotTests(unittest.TestCase):
    def test_dry_run_and_no_authorization_create_no_client(self):
        factory=Mock();report=execute_synthetic_pilot(client_factory=factory)
        self.assertEqual(report['aws_calls'],0);self.assertEqual(report['cases'],12)
        with self.assertRaises(ValueError):execute_synthetic_pilot(execute=True,client_factory=factory)
        factory.assert_not_called()

    def test_timeout_is_not_retried_and_second_execution_is_blocked(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            for name in ['manifest.json','requests.json']:shutil.copy2(PILOT/name,folder/name)
            manifest=json.loads((folder/'manifest.json').read_text());manifest['pricing_publication_date']=datetime.now(timezone.utc).isoformat();(folder/'manifest.json').write_text(json.dumps(manifest))
            client=Mock();client.converse.side_effect=TimeoutError()
            report=execute_synthetic_pilot(execute=True,authorization_id='synthetic-unit-test-only',folder=folder,client_factory=lambda:client)
            self.assertEqual(report['calls_attempted'],1);self.assertEqual(client.converse.call_count,1)
            self.assertFalse(report['release_allowed'])
            with self.assertRaises(ValueError):execute_synthetic_pilot(execute=True,authorization_id='synthetic-unit-test-only',folder=folder,client_factory=lambda:client)

    def test_provider_error_details_are_preserved_without_retry(self):
        from botocore.exceptions import ClientError
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            for name in ['manifest.json','requests.json']:shutil.copy2(PILOT/name,folder/name)
            manifest=json.loads((folder/'manifest.json').read_text());manifest['pricing_publication_date']=datetime.now(timezone.utc).isoformat();(folder/'manifest.json').write_text(json.dumps(manifest))
            client=Mock();client.converse.side_effect=ClientError({'Error':{'Code':'AccessDeniedException','Message':'Synthetic rejection'},'ResponseMetadata':{'RequestId':'synthetic-id','HTTPStatusCode':403}},'Converse')
            report=execute_synthetic_pilot(execute=True,authorization_id='synthetic-unit-test-only',folder=folder,client_factory=lambda:client)
            self.assertEqual(client.converse.call_count,1)
            self.assertEqual(report['cases'][0]['provider_error']['code'],'AccessDeniedException')
            self.assertEqual(report['cases'][0]['provider_error']['http_status'],403)
