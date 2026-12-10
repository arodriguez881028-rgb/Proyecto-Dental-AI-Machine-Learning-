import unittest
from citation_utils import validate_citations_semantic


class Engine:
    def relation(self,*args):return {'entailment':.99,'neutral':.005,'contradiction':.005}


class SemanticCitationTests(unittest.TestCase):
    def p(self,text):return [{'ref':'F1','source':'synthetic.txt','page':1,'text':text}]

    def test_positive_paraphrase_and_invented_reference(self):
        p=self.p('El control se realiza después de una semana.')
        r=validate_citations_semantic('El control ocurre a los siete días. [F1, p. 1]',p,Engine())
        self.assertTrue(r['valid_experimental']);self.assertFalse(r['generation_allowed'])
        self.assertFalse(validate_citations_semantic('El control ocurre a los siete días. [F9, p. 1]',p,Engine())['valid_experimental'])

    def test_negation_condition_and_exception_omissions(self):
        for premise,claim in [('No se permite X.','Se permite X.'),('X se permite si ocurre A.','X se permite.'),('Se prohíbe X salvo B.','Se prohíbe X.')]:
            self.assertFalse(validate_citations_semantic(claim+' [F1, p. 1]',self.p(premise),Engine())['valid_experimental'])

    def test_contradiction_or_neutral_rejected(self):
        class NotEntailed:
            def relation(self,*_):return {'entailment':.01,'neutral':.1,'contradiction':.89}
        self.assertFalse(validate_citations_semantic('X se aconseja. [F1, p. 1]',self.p('Y se aconseja.'),NotEntailed())['valid_experimental'])

    def test_empty_claim_cannot_be_entailed(self):
        self.assertFalse(validate_citations_semantic('[F1, p. 1]',self.p('Texto.'),Engine())['valid_experimental'])
