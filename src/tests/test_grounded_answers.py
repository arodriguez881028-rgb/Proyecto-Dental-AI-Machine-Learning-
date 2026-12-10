"""Fixtures de lógica ficticia, no evidencia ni validación clínica real."""
import copy,json,tempfile,hashlib,unittest
from pathlib import Path
from unittest.mock import Mock,patch
from helpers import QUESTION,passage,reviews_for
from grounded_answers import audit_answer,validate_answer,align_model_answer,claim_fingerprint,component_plan_digest,passage_fingerprint
from clinical_review_store import ReviewStore
from semantic_sufficiency import question_digest,evidence_digest
from structured_generation import generate_draft,run_reviewed_case,TOOL_NAME,DraftBlocked
from bedrock_adapter import BedrockConfig,RemoteGenerationError

COMPONENTS=[{'id':'context','description':'Condición A del protocolo ficticio.'}]


def approved_case(language='es'):
    text='En el protocolo ficticio, X se permite únicamente si se cumple la condición A.' if language=='es' else 'In this fictional protocol, X is permitted only when condition A holds.'
    p=passage(text=text);p['metadata']['language']=language
    claim={'id':'A1','text_es':text if language=='es' else 'En este protocolo ficticio, X se permite únicamente cuando se cumple la condición A.',
           'component_ids':['context'],'evidence':[{'ref':'F1','quote':text,'start_char':0,'end_char':len(text)}]}
    payload={'status':'answer','language':'es','claims':[claim],'abstention_reason':None}
    approval=reviews_for(p);approval['adjudication']['component_plan_sha256']=component_plan_digest(COMPONENTS)
    return p,payload,approval


def claim_review():
    return {'human_verified':True,'reviewer':'synthetic-test-fixture','reviewed_at':'2026-12-05',
            'language':'es','entailment_confirmed':True,'conditions_preserved':True,'rationale':'Solo fixture sintético para probar el contrato.'}


def fake_response(payload):
    model=copy.deepcopy(payload)
    for c in model['claims']:
        for s in c['evidence']:s.pop('start_char');s.pop('end_char')
    return {'stopReason':'tool_use','output':{'message':{'content':[{'toolUse':{'name':TOOL_NAME,'input':model}}]}},'usage':{'inputTokens':100,'outputTokens':80}}


class GroundedAnswerTests(unittest.TestCase):
    def test_literal_spanish_requires_guard_and_component_review(self):
        p,payload,approval=approved_case()
        self.assertTrue(validate_answer(payload,QUESTION,[p],COMPONENTS,**approval)['release_allowed'])
        self.assertFalse(validate_answer(payload,QUESTION,[p],COMPONENTS)['release_allowed'])
        approval['adjudication'].pop('component_plan_sha256')
        self.assertFalse(validate_answer(payload,QUESTION,[p],COMPONENTS,**approval)['release_allowed'])

    def test_translation_keeps_english_original_and_needs_exact_review(self):
        p,payload,approval=approved_case('en');original=copy.deepcopy(p)
        self.assertTrue(audit_answer(payload,[p],COMPONENTS)['structurally_valid'])
        self.assertFalse(validate_answer(payload,QUESTION,[p],COMPONENTS,**approval)['release_allowed'])
        records={claim_fingerprint(payload['claims'][0],[p]):claim_review()}
        result=validate_answer(payload,QUESTION,[p],COMPONENTS,claim_reviews=records,**approval)
        self.assertTrue(result['release_allowed']);self.assertIn('únicamente cuando',result['answer']);self.assertIn('[F1, p. 1]',result['answer'])
        self.assertEqual(p,original)
        payload['claims'][0]['text_es']='X se permite siempre.'
        self.assertFalse(validate_answer(payload,QUESTION,[p],COMPONENTS,claim_reviews=records,**approval)['release_allowed'])

    def test_omitted_negation_or_condition_not_approved_by_exact_quote(self):
        p,payload,approval=approved_case()
        for text in ['X se permite siempre.','X no se permite.']:
            bad=copy.deepcopy(payload);bad['claims'][0]['text_es']=text
            self.assertTrue(audit_answer(bad,[p],COMPONENTS)['structurally_valid'])
            self.assertFalse(validate_answer(bad,QUESTION,[p],COMPONENTS,**approval)['release_allowed'])

    def test_wrong_ref_quote_offsets_and_unknown_component(self):
        p,payload,_=approved_case()
        for field,value in [('ref','F9'),('quote','Texto inventado'),('start_char',1),('end_char',99999)]:
            bad=copy.deepcopy(payload);bad['claims'][0]['evidence'][0][field]=value
            self.assertFalse(audit_answer(bad,[p],COMPONENTS)['structurally_valid'])
        bad=copy.deepcopy(payload);bad['claims'][0]['component_ids']=['other']
        self.assertFalse(audit_answer(bad,[p],COMPONENTS)['structurally_valid'])
        self.assertFalse(audit_answer(payload,[p],COMPONENTS+[{'id':'missing','description':'Otra parte esencial'}])['structurally_valid'])

    def test_free_text_extra_fields_and_wrong_language_rejected(self):
        p,payload,_=approved_case()
        for bad in [{**payload,'free_answer':'Texto sin evidencia'}, {**payload,'language':'en'}, {**payload,'claims':[]}]:
            self.assertFalse(audit_answer(bad,[p],COMPONENTS)['structurally_valid'])

    def test_abstention_has_no_claims(self):
        p,payload,_=approved_case();abst={'status':'abstention','language':'es','claims':[],'abstention_reason':'Falta evidencia.'}
        self.assertTrue(audit_answer(abst,[p],COMPONENTS)['structurally_valid'])
        self.assertFalse(validate_answer(abst,QUESTION,[p],COMPONENTS)['release_allowed'])
        abst['claims']=payload['claims'];self.assertFalse(audit_answer(abst,[p],COMPONENTS)['structurally_valid'])

    def test_unicode_alignment_and_ambiguous_quote(self):
        p,payload,_=approved_case();response=fake_response(payload)['output']['message']['content'][0]['toolUse']['input']
        self.assertEqual(align_model_answer(response,[p]),payload)
        p['text']='Revisión. Revisión.';response['claims'][0]['evidence'][0]['quote']='Revisión.'
        with self.assertRaises(ValueError):align_model_answer(response,[p])

    def test_source_metadata_change_invalidates_claim_review(self):
        p,payload,_=approved_case('en');key=claim_fingerprint(payload['claims'][0],[p])
        p['metadata']['organization']='AAPD'
        self.assertNotEqual(key,claim_fingerprint(payload['claims'][0],[p]))


class ReviewStoreTests(unittest.TestCase):
    def make_store(self,folder,p,payload,approval,human=True):
        pdf_dir=Path(folder)/'pdfs';pdf_dir.mkdir();(pdf_dir/p['source']).write_bytes(b'SYNTHETIC TEST FILE, NOT A CLINICAL DOCUMENT')
        record={'human_verified':human,'reviewer':'synthetic-fixture','reviewed_at':'2026-12-05','rationale':'Solo contrato de prueba.',
                'review_scope':'full_chunk_with_context','context_compatible':True,'table_verified':True,
                'passage_sha256':passage_fingerprint(p),'pdf_sha256':hashlib.sha256((pdf_dir/p['source']).read_bytes()).hexdigest()}
        data={'schema_version':1,'passage_reviews':{p['chunk_id']:record},'question_reviews':{question_digest(QUESTION):{**approval['adjudication'],'components':COMPONENTS}},
              'claim_reviews':{claim_fingerprint(payload['claims'][0],[p]):claim_review()}}
        path=Path(folder)/'reviews.json';path.write_text(json.dumps(data));return ReviewStore(path,pdf_dir)

    def test_overlay_does_not_change_original_and_cannot_override_exclusion(self):
        p,payload,approval=approved_case();p['evidence_validation']['status']='requires_review';original=copy.deepcopy(p)
        with tempfile.TemporaryDirectory() as folder:
            store=self.make_store(folder,p,payload,approval);result=store.prepare(QUESTION,[p],COMPONENTS)
            self.assertEqual(result['passages'][0]['evidence_validation']['status'],'candidate');self.assertEqual(p,original)
            p['evidence_validation']['status']='excluded';result=store.prepare(QUESTION,[p],COMPONENTS)
            self.assertEqual(result['reviews'],{})

    def test_unreviewed_stale_pdf_and_stale_question_fail_closed(self):
        p,payload,approval=approved_case()
        with tempfile.TemporaryDirectory() as folder:
            store=self.make_store(folder,p,payload,approval,human=False)
            self.assertEqual(store.prepare(QUESTION,[p],COMPONENTS)['reviews'],{})
        with tempfile.TemporaryDirectory() as folder:
            store=self.make_store(folder,p,payload,approval);(store.pdf_dir/p['source']).write_bytes(b'MODIFIED')
            self.assertEqual(store.prepare(QUESTION,[p],COMPONENTS)['reviews'],{})
            self.assertIsNone(store.prepare(QUESTION+' distinta',[p],COMPONENTS)['adjudication'])

    def test_changed_chunk_and_component_plan_fail_closed(self):
        p,payload,approval=approved_case()
        with tempfile.TemporaryDirectory() as folder:
            store=self.make_store(folder,p,payload,approval)
            changed=copy.deepcopy(p);changed['text']+=' Cambio.'
            self.assertEqual(store.prepare(QUESTION,[changed],COMPONENTS)['reviews'],{})
            self.assertIsNone(store.prepare(QUESTION,[p],[{'id':'context','description':'Otro significado'}])['adjudication'])

    def test_full_pipeline_mock_spanish_answer_from_english(self):
        from rag_app import run_query
        p,payload,approval=approved_case('en');p['metadata']['verification_status']='pendiente';p['stored_chunk_metadata']['verification_status']='pendiente'
        with tempfile.TemporaryDirectory() as folder:
            store=self.make_store(folder,p,payload,approval)
            client=Mock();client.converse.return_value=fake_response(payload)
            cfg=BedrockConfig(enabled=True,authorization_id='synthetic-tests-only')
            with patch('rag_app.hybrid_retrieve',return_value=[p]):
                result=run_query(QUESTION,Path('unused'),mode='rag',review_store=store,remote_config=cfg,client_factory=lambda:client)
            self.assertEqual(result['status'],'answer');self.assertIn('únicamente cuando',result['message'])
            self.assertEqual(p['metadata']['verification_status'],'pendiente')


class StructuredGenerationTests(unittest.TestCase):
    def test_no_client_before_flag_guard_and_component_check(self):
        p,payload,approval=approved_case();factory=Mock()
        with self.assertRaises(DraftBlocked):generate_draft(QUESTION,[p],COMPONENTS,client_factory=factory,**approval)
        cfg=BedrockConfig(enabled=True,authorization_id='synthetic-tests-only')
        with self.assertRaises(DraftBlocked):generate_draft(QUESTION,[p],COMPONENTS,config=cfg,client_factory=factory)
        factory.assert_not_called()

    def test_valid_draft_is_not_a_published_response(self):
        p,payload,approval=approved_case('en');client=Mock();client.converse.return_value=fake_response(payload)
        result=generate_draft(QUESTION,[p],COMPONENTS,config=BedrockConfig(enabled=True,authorization_id='synthetic-test'),client_factory=lambda:client,**approval)
        self.assertFalse(result['release_allowed']);self.assertEqual(result['payload'],payload)
        self.assertEqual(client.converse.call_args.kwargs['toolConfig']['toolChoice']['tool']['name'],TOOL_NAME)

    def test_truncation_wrong_tool_and_provider_errors_fail_closed(self):
        p,payload,approval=approved_case();cfg=BedrockConfig(enabled=True,authorization_id='synthetic-test')
        for response in [{**fake_response(payload),'stopReason':'max_tokens'}, {'stopReason':'tool_use','output':{'message':{'content':[{'text':'Texto libre'}]}}}]:
            client=Mock();client.converse.return_value=response
            with self.assertRaises(RemoteGenerationError):generate_draft(QUESTION,[p],COMPONENTS,config=cfg,client_factory=lambda:client,**approval)
        client=Mock();client.converse.side_effect=TimeoutError()
        with self.assertRaises(RemoteGenerationError):generate_draft(QUESTION,[p],COMPONENTS,config=cfg,client_factory=lambda:client,**approval)


class ReviewedEvidenceSelectionTests(unittest.TestCase):
    make_store=ReviewStoreTests.make_store
    # Casos nuevos para la selección; no se heredan ni se repiten los tests base.
    __unittest_skip__=False

    def test_selected_evidence_is_complete_and_stably_referenced(self):
        p,payload,approval=approved_case()
        with tempfile.TemporaryDirectory() as folder:
            store=self.make_store(folder,p,payload,approval)
            record=store.data['question_reviews'][question_digest(QUESTION)]
            record['evidence_chunk_ids']=[p['chunk_id']]
            p['ref']='F3';other=passage(chunk_id='other',ref='F1')
            prepared=store.prepare(QUESTION,[other,p],COMPONENTS)
            self.assertEqual(len(prepared['passages']),1);self.assertEqual(prepared['passages'][0]['ref'],'F1')
            self.assertIsNotNone(prepared['adjudication'])
            prepared=store.prepare(QUESTION,[other],COMPONENTS)
            self.assertEqual(prepared['passages'],[]);self.assertIsNone(prepared['adjudication'])
