"""Frozen diagnostic metrics for the ID experiment; never semantic/human judgments."""
from grounded_answers import digest


def assess(job,row):
    decoded=row.get('decoded',{});value=decoded.get('model_generated_unchanged',{})
    logical=value.get('result',{});claims=logical.get('claims',[])
    selected=[eid for c in claims for eid in c.get('evidence_ids',[])]
    target=set(job['case']['reference']['minimum_relevant_evidence_ids'])
    selected_set=set(selected);bindings=decoded.get('backend_bindings',[])
    resolved=[b['evidence_id'] for b in bindings]
    metadata_exact=all(b['resolved_passage']==job['mapping']['entries'].get(b['evidence_id']) for b in bindings)
    expected=job['case']['expected_status'];record=row.get('record',{})
    return {'id':job['id'],'request_sha256':job['request_sha256'],'mapping_sha256':job['mapping_sha256'],
      'raw_response_sha256':digest(record['response']) if 'response' in record else None,
      'structural_contract_valid':decoded.get('structural_valid',False),
      'ids_resolution':{'selected_n':len(selected),'resolved_n':len(resolved),'all_correctly_resolved':decoded.get('id_resolution_valid',False) and selected==resolved},
      'metadata_integrity':metadata_exact and decoded.get('metadata_integrity_valid',False),
      'selection_vs_frozen_minimal_reference':{'necessary_selected_ids':sorted(selected_set&target),'necessary_omitted_ids':sorted(target-selected_set),'additional_ids_outside_minimal_reference':sorted(selected_set-target),'selected_ids':selected,'reference_minimal_ids':sorted(target),'semantic_relevance_proof':False,'note':'Extra evidence can be pertinent but unnecessary; local semantic inspection must decide, not ID intersection alone.'},
      'expected_status':expected,'observed_status':logical.get('status'),'state_matches_reference':logical.get('status')==expected,
      'abstention_has_zero_claims_and_ids':not claims and not selected if logical.get('status')=='abstention' else None,
      'abstention_reason_semantically_adequate':None,
      'per_claim_semantic_support':[{'claim_id':c.get('id'),'relation':None,'all_selected_evidence_pertinent':None,'unsupported_critical_claim':None} for c in claims],
      'semantic_completeness':None,'conditions_preserved':None,'negations_preserved':None,
      'resolved_documental_contract_valid':decoded.get('documental_contract_valid',False),
      'literal_citations_origin':'backend original allowlist text, not model transcription achievement',
      'latency_seconds':record.get('latency_seconds'),'usage':record.get('usage'),'estimated_cost_usd':record.get('estimated_cost_usd'),
      'inspection_authority_required':'assistant_local_provisional_AI_separate_from_human','human_judgments':None,'release_allowed':False}
