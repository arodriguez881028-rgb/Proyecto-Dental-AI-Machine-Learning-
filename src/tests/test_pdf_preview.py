import unittest
from pdf_preview import render_original_page


class PDFPreviewTests(unittest.TestCase):
    def test_path_and_page_validation(self):
        for source,page in [('../secret.pdf',1),('guide.pdf',0),('guide.pdf','1')]:
            with self.assertRaises(ValueError):render_original_page(source,page)
