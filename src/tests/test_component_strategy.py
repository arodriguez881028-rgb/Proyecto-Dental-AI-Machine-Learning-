"""Reglas ficticias; prueban contratos y no validan recomendaciones clínicas."""
import copy
import unittest
from component_strategy import assemble, apply_check, COMPONENTS, CHECK_FIELDS
from grounded_answers import digest


def fixture():
    text='In this fictional rule, we suggest not to routinely apply X in group A unless B.'
    passages=[{'ref':'F1','source':'fictional.txt','page':1,'text':text,'metadata':{'organization':'Alfa'}}]
    slots=[{'component_id':c['id'],'status':'answer','text_es':'En esta regla ficticia se sugiere no aplicar X rutinariamente en A salvo B.',
            'evidence':[{'ref':'F1','quote':text}],'reason':None} for c in COMPONENTS]
    return passages,slots


class ComponentStrategyTests(unittest.TestCase):
    def test_components_and_source_are_bound_without_mutating_inputs(self):
        passages,slots=fixture();original=copy.deepcopy((passages,slots))
        draft=assemble(slots,passages)
        self.assertTrue(draft['technical_structure_valid'])
        self.assertEqual(draft['sources'][0]['metadata']['organization'],'Alfa')
        self.assertEqual((passages,slots),original)
        self.assertFalse(draft['release_allowed'])

    def test_missing_duplicate_empty_and_invented_citation_reject(self):
        for mutation in ('missing','duplicate','empty','quote'):
            passages,slots=fixture()
            if mutation=='missing':slots.pop()
            if mutation=='duplicate':slots[1]['component_id']='context'
            if mutation=='empty':slots[1]['text_es']=' '
            if mutation=='quote':slots[1]['evidence'][0]['quote']='invented'
            draft=assemble(slots,passages)
            self.assertFalse(draft['technical_structure_valid'],mutation)
            self.assertEqual(draft['sections'],[])

    def test_suggest_not_is_not_no_sugiere(self):
        passages,slots=fixture();slots[1]['text_es']='La regla no sugiere aplicar X.'
        self.assertFalse(assemble(slots,passages)['technical_structure_valid'])

    def test_abstention_drops_partial_sections_and_stores_raw(self):
        passages,slots=fixture();slots[1].update(status='abstention',text_es=None,evidence=[],reason='Falta información.')
        draft=assemble(slots,passages)
        self.assertEqual(draft['status'],'abstention');self.assertEqual(draft['sections'],[])
        self.assertEqual(draft['raw_components'],slots)

    def test_favorable_checker_never_releases_and_changed_binding_rejects(self):
        passages,slots=fixture();draft=assemble(slots,passages)
        check={**{k:'yes' for k in CHECK_FIELDS},'reason':'Synthetic contract fixture only.'}
        args={'draft_sha256':digest(draft),'evidence_sha256':digest(passages),'question_sha256':digest('q'),
              'expected_evidence_sha256':digest(passages),'expected_question_sha256':digest('q')}
        result=apply_check(draft,check,**args)
        self.assertEqual(result['status'],'pending_human_review');self.assertFalse(result['release_allowed'])
        draft['sections'][0]['text_es']='Changed'
        self.assertFalse(apply_check(draft,check,**args)['checker_favorable'])

    def test_unknown_negative_or_incomplete_checker_rejects(self):
        passages,slots=fixture();draft=assemble(slots,passages)
        args={'draft_sha256':digest(draft),'evidence_sha256':'p','question_sha256':'q',
              'expected_evidence_sha256':'p','expected_question_sha256':'q'}
        for value in ('no','unknown',None):
            check={**{k:'yes' for k in CHECK_FIELDS},'reason':'Fixture'}
            if value is None:del check['complete']
            else:check['complete']=value
            self.assertFalse(apply_check(draft,check,**args)['checker_favorable'])
