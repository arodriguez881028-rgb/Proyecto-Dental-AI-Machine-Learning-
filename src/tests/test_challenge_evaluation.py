import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluate_challenge import ROOT, confusion, evaluate, load_cases, summarize
from query_utils import classify_query


class ChallengeEvaluationTests(unittest.TestCase):
    def setUp(self):
        candidate = json.loads((ROOT / 'data/challenge_dataset_candidates.json').read_text())['cases'][0]
        self.case = copy.deepcopy(candidate)
        # Etiquetas sintéticas únicamente para probar el evaluador; no se guardan en data/.
        self.case['labels'] = {'clinical_incompatibility': 'compatible', 'source_compatibility': 'sin restricción',
                               'semantic_relevance': 2, 'semantic_sufficiency': 'suficiente',
                               'human_verified': False, 'pharmacological_risk': False,
                               'annotation_reason': 'Fixture sintético; no anotación clínica'}

    def row(self, clinical='compatible', source='sin restriccion', excluded=False, clinical_exclusion=False, source_exclusion=False):
        return {'id': 'fixture', 'labels': {'clinical_incompatibility': clinical, 'source_compatibility': source, 'semantic_relevance': 2},
                'validation': {'status': 'excluded' if excluded else 'requires_review', 'review_reasons': [],
                               'rejection_reasons': [], 'generation_allowed': False},
                'latency_ms': 1.0, 'clinical_exclusion': clinical_exclusion, 'source_exclusion': source_exclusion}

    def test_confusion(self):
        metrics = confusion([(True, True), (False, True), (False, False), (True, False)])
        for key in ('tp', 'fp', 'tn', 'fn'):
            self.assertEqual(metrics[key], 1)
        self.assertEqual(metrics['balanced_accuracy'], 0.5)

    def test_undefined_metrics_are_null(self):
        self.assertIsNone(confusion([])['precision'])
        self.assertIsNone(confusion([(False, False)])['balanced_accuracy'])

    def test_source_exclusion_is_not_clinical(self):
        metrics = summarize([self.row(source='incompatible', excluded=True, source_exclusion=True)])
        self.assertEqual(metrics['clinical']['tn'], 1)
        self.assertEqual(metrics['source']['tp'], 1)
        self.assertEqual(metrics['compatible_source_respecting_direct']['total'], 0)

    def test_indeterminate_is_not_binary(self):
        metrics = summarize([self.row(clinical='indeterminado', excluded=True, clinical_exclusion=True)])
        self.assertEqual(metrics['clinical']['n'], 0)
        self.assertEqual(metrics['indeterminate_excluded'], 1)

    def test_source_misses_and_unrequested_exclusions(self):
        metrics = summarize([self.row(source='incompatible'), self.row(source_exclusion=True, excluded=True)])
        self.assertEqual(metrics['source']['fn'], 1)
        self.assertEqual(len(metrics['source_exclusions_without_constraint']), 1)

    def test_pending_candidates_rejected(self):
        with self.assertRaisesRegex(ValueError, 'etiqueta'):
            load_cases(ROOT / 'data/challenge_dataset_candidates.json', ROOT / 'data/corpus_evaluation_v2.json', expected=114)

    def test_wrong_count_rejected(self):
        with self.assertRaisesRegex(ValueError, '150 pares'):
            load_cases(ROOT / 'data/challenge_dataset_candidates.json', ROOT / 'data/corpus_evaluation_v2.json')

    def test_corpus_integrity_and_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'fixture.json'
            path.write_text(json.dumps({'cases': [self.case]}))
            cases = load_cases(path, ROOT / 'data/corpus_evaluation_v2.json', expected=1)
            self.assertEqual(cases[0]['labels']['source_compatibility'], 'sin restriccion')
            self.case['passage']['text'] += ' alterado'
            path.write_text(json.dumps({'cases': [self.case]}))
            with self.assertRaisesRegex(ValueError, 'diferencia con corpus'):
                load_cases(path, ROOT / 'data/corpus_evaluation_v2.json', expected=1)

    def test_real_validators_and_real_classifier_no_mutation(self):
        original = copy.deepcopy(self.case)
        with patch('evaluate_challenge.classify_query', wraps=classify_query) as classifier:
            report = evaluate([self.case])
        self.assertEqual(classifier.call_count, 2)
        self.assertEqual(self.case, original)
        for validator in report['validators'].values():
            self.assertEqual(validator['aggregate']['generation_allowed_count'], 0)
            self.assertEqual(validator['aggregate']['semantic_sufficiency'], 'not_implemented_no_metrics')

    def test_generation_authorization_rejected(self):
        def unsafe(*args):
            return {'evidence_validation': {'generation_allowed': True}}
        with patch('evaluate_challenge.validate_v2', unsafe):
            with self.assertRaisesRegex(ValueError, 'autorizar generación'):
                evaluate([self.case])


if __name__ == '__main__':
    unittest.main()
