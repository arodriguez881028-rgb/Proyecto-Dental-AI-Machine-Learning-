import json
import sqlite3
import unittest
from contextlib import closing
from unittest.mock import patch
from pathlib import Path
from hybrid_retriever import hybrid_retrieve
from query_utils import classify_query

ROOT = Path(__file__).resolve().parents[1]


class RetrievalTests(unittest.TestCase):
    def test_real_readonly_index_mocked_embedding(self):
        db = ROOT / 'data/indice_v2.sqlite3'
        with closing(sqlite3.connect(f'{db.as_uri()}?mode=ro', uri=True)) as conn:
            vector = json.loads(conn.execute('select vector from chunks limit 1').fetchone()[0])
        q = 'caries'
        with patch('rag_app.embed_texts', return_value=[vector]):
            results = hybrid_retrieve(q, q, db, classify_query(q), candidate_k=40)
        self.assertTrue(results)
        self.assertTrue(all('chunk_id' in p and 'stored_chunk_metadata' in p for p in results))

    def test_ollama_failure_propagates(self):
        with patch('rag_app.embed_texts', side_effect=RuntimeError('offline')):
            with self.assertRaises(RuntimeError):
                hybrid_retrieve('caries', 'caries', ROOT / 'data/indice_v2.sqlite3', classify_query('caries'))
