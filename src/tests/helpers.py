from semantic_sufficiency import evidence_digest, question_digest

QUESTION = '¿Qué indica el protocolo sobre caries?'


def passage(**changes):
    p = {'chunk_id': 'synthetic-only', 'source': 'fixture.pdf', 'page': 1, 'ref': 'F1',
         'text': 'El protocolo describe los criterios documentales de caries.', 'score': .5,
         'metadata': {'organization': 'ADA', 'verification_status': 'verificado', 'population': ['adulta', 'pediatrica']},
         'stored_chunk_metadata': {'verification_status': 'verificado'},
         'possible_table': False, 'evidence_validation': {'status': 'candidate', 'generation_allowed': False}}
    p.update(changes)
    return p


def reviews_for(p, question=QUESTION):
    reviews = {p['chunk_id']: {'human_verified': True, 'reviewer': 'test-fixture', 'reviewed_at': '2026-12-05',
                             'context_compatible': True, 'table_verified': True, 'evidence_sha256': evidence_digest([p])}}
    adjudication = {'human_verified': True, 'reviewer': 'test-fixture', 'reviewed_at': '2026-12-05',
                    'question_sha256': question_digest(question), 'evidence_sha256': evidence_digest([p]),
                    'status': 'sufficient', 'rationale': 'Fixture de integración, no evaluación clínica.'}
    return {'reviews': reviews, 'adjudication': adjudication}
