import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from source_quality import notice_for


class SourceQualityTests(unittest.TestCase):
    def setup_files(self,p):
        pdf=p/'fixture.pdf';pdf.write_bytes(b'PDF fixture')
        registry=p/'registry.json';registry.write_text(json.dumps({'documents':{'fixture.pdf':{
            'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest(),'local_revision':2022,'publisher_revision':2026,
            'publisher_url':'https://www.aapd.org/official.pdf'}}}))
        return pdf,registry

    def test_notice_requires_exact_reviewed_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);pdf,registry=self.setup_files(p)
            self.assertEqual(notice_for(pdf.name,pdf_dir=p,registry_path=registry)['status'],'newer_editorial_revision_available')
            pdf.write_bytes(b'changed')
            self.assertEqual(notice_for(pdf.name,pdf_dir=p,registry_path=registry)['status'],'review_stale')

    def test_absence_or_path_traversal_does_not_invent_audit(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);pdf,registry=self.setup_files(p)
            self.assertIsNone(notice_for('../fixture.pdf',pdf_dir=p,registry_path=registry))
            self.assertIsNone(notice_for('unknown.pdf',pdf_dir=p,registry_path=registry))
            self.assertIsNone(notice_for('fixture.pdf',pdf_dir=p,registry_path=p/'missing.json'))

    def test_untrusted_external_link_is_not_returned(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);pdf,registry=self.setup_files(p);data=json.loads(registry.read_text())
            data['documents']['fixture.pdf']['publisher_url']='https://example.invalid/';registry.write_text(json.dumps(data))
            self.assertIsNone(notice_for(pdf.name,pdf_dir=p,registry_path=registry)['current_source_url'])


if __name__=='__main__':unittest.main()
