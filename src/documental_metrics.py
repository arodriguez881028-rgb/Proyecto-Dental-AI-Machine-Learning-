"""Métricas documentales: comprobaciones mecánicas y juicios vinculados separados.

No llama a modelos. Un juicio semántico debe identificar autoridad, revisor,
fecha, justificación, hash del manifiesto y hash del payload exacto.
Ausencia de juicio = desconocido, nunca éxito ni fracaso semántico.
"""
import argparse
import json
import math
import statistics
from pathlib import Path
from jsonschema import Draft202012Validator
from grounded_answers import ANSWER_SCHEMA, audit_answer, digest


def rate(values):
    if any(v is not None and type(v) is not bool for v in values):
        raise ValueError('Un juicio debe ser booleano o null')
    known = [v for v in values if isinstance(v, bool)]
    return {'value': sum(known) / len(known) if known else None,
            'judged': len(known), 'eligible': len(values),
            'coverage': len(known) / len(values) if values else None}


def _bound_judgment(judgments, authority, manifest, case, payload):
    matches = [j for j in judgments if j.get('authority') == authority
               and j.get('manifest_sha256') == digest(manifest)
               and j.get('payload_sha256') == digest(payload)
               and j.get('case_id') == case['id']]
    if len(matches) > 1:
        raise ValueError('Adjudicaciones duplicadas para el mismo payload y autoridad')
    if not matches:
        return {}
    j = matches[0]
    if not all(j.get(k) for k in ('reviewer', 'reviewed_at', 'rationale')):
        raise ValueError('Juicio sin trazabilidad del revisor')
    return j


def evaluate(manifest, results, judgments=()):
    """results: una fila por intento, id, response/payload/error/usage/latency_seconds.

    citation_precision = enlaces cita→afirmación semánticamente sustentadores /
    enlaces juzgados; citation_recall = afirmaciones sustentadas por sus citas /
    afirmaciones juzgadas. Completeness = hechos de referencia cubiertos /
    hechos de referencia juzgados, también para abstenciones recibidas.
    """
    cases = {c['id']: c for c in manifest['cases']}
    if len({r['id'] for r in results}) != len(results):
        raise ValueError('Intentos duplicados')
    deterministic = {k: [] for k in ('schema_validity', 'citation_validity',
                                    'structural_validity', 'source_compliance')}
    semantic = {a: {k: [] for k in ('citation_precision', 'citation_recall',
        'claim_faithfulness', 'answer_completeness', 'answer_relevance',
        'unsupported_claim_rate', 'contradiction_rate', 'negation_preservation',
        'conditional_preservation', 'translation_fidelity')}
        for a in ('ai_assisted', 'human')}
    rows = []; status_pairs = []; latencies = []; tokens = {'inputTokens': 0, 'outputTokens': 0}
    usage_rows = 0; costs = []; operational = []
    for r in results:
        c = cases[r['id']]; p = r.get('payload'); received = isinstance(r.get('response'), dict)
        operational.append(received)
        if isinstance(r.get('latency_seconds'), (int, float)):
            latencies.append(r['latency_seconds'])
        usage = r.get('usage', (r.get('response') or {}).get('usage', {}))
        if all(isinstance(usage.get(k), int) and usage[k] >= 0 for k in tokens):
            usage_rows += 1
            for k in tokens: tokens[k] += usage[k]
        if isinstance(r.get('estimated_usage_cost_usd'), (int, float)):
            costs.append(r['estimated_usage_cost_usd'])
        schema = bool(p is not None and not list(Draft202012Validator(ANSWER_SCHEMA).iter_errors(p)))
        deterministic['schema_validity'].append(schema)
        audit = audit_answer(p, c['passages'], c['components']) if schema else None
        deterministic['structural_validity'].append(bool(audit and audit['structurally_valid']))
        row = {'id': c['id'], 'provider_response_received': received,
               'schema_valid': schema, 'audit': audit, 'semantic_release_allowed': False}
        if not schema:
            rows.append(row); continue
        by_ref = {x['ref']: x for x in c['passages']}
        for claim in p['claims']:
            for s in claim['evidence']:
                original = by_ref.get(s['ref']); start, end = s['start_char'], s['end_char']
                deterministic['citation_validity'].append(bool(original and 0 <= start < end <= len(original['text'])
                    and original['text'][start:end] == s['quote']))
                requested = c.get('requested_organization')
                if requested:
                    organization = (original or {}).get('metadata', {}).get('organization')
                    deterministic['source_compliance'].append(organization == requested if organization else None)
        status_pairs.append((p['status'], c['expected_status']))
        for authority, metrics in semantic.items():
            j = _bound_judgment(judgments, authority, manifest, c, p)
            claim_judgments = j.get('claims', {})
            if not set(claim_judgments) <= {x['id'] for x in p['claims']}:
                raise ValueError('Juicio de afirmación inexistente')
            for claim in p['claims']:
                cj = claim_judgments.get(claim['id'], {})
                relation = cj.get('relation')
                if relation not in (None, 'supported', 'unsupported', 'contradicted'):
                    raise ValueError('Relación semántica desconocida')
                for metric, value in (('claim_faithfulness', 'supported'), ('unsupported_claim_rate', 'unsupported'),
                                      ('contradiction_rate', 'contradicted')):
                    metrics[metric].append(relation == value if relation else None)
                metrics['answer_relevance'].append(cj.get('relevant'))
                metrics['citation_recall'].append(cj.get('supported_by_citations'))
                links = cj.get('citation_links', {})
                if not set(links) <= {str(i) for i in range(len(claim['evidence']))}:
                    raise ValueError('Índice de cita adjudicada fuera de rango')
                metrics['citation_precision'].extend(links.get(str(i)) for i in range(len(claim['evidence'])))
                languages = {by_ref[s['ref']].get('metadata', {}).get('language')
                             for s in claim['evidence'] if s['ref'] in by_ref}
                if languages - {'es'}:
                    metrics['translation_fidelity'].append(cj.get('translation_faithful'))
            facts = j.get('reference_facts_covered', {})
            if not set(facts) <= {f['id'] for f in c['allowed_claims']}:
                raise ValueError('Hecho de referencia adjudicado inexistente')
            metrics['answer_completeness'].extend(facts.get(f['id']) for f in c['allowed_claims'])
            for key, metric in (('preserve_negations', 'negation_preservation'),
                                ('preserve_conditions_and_exceptions', 'conditional_preservation')):
                values = j.get(key, {})
                if not set(values) <= {str(i) for i in range(len(c[key]))}:
                    raise ValueError('Condición adjudicada fuera de rango')
                metrics[metric].extend(values.get(str(i)) for i in range(len(c[key])))
        rows.append(row)
    predicted = [x for x in status_pairs if x[0] == 'abstention']
    expected = [x for x in status_pairs if x[1] == 'abstention']
    return {'manifest_sha256': digest(manifest), 'clinical_validation': False,
        'scope': 'development_documentary_provisional_references', 'planned_cases': len(cases),
        'attempted_cases': len(results), 'operational_success': rate(operational),
        'deterministic': {k: rate(v) for k, v in deterministic.items()},
        'semantic': {a: {k: rate(v) for k, v in m.items()} for a, m in semantic.items()},
        'abstention_precision_provisional': rate([a == b for a, b in predicted]),
        'abstention_recall_provisional': rate([a == b for a, b in expected]),
        'status_denominator': len(status_pairs), 'failed_or_invalid_excluded_from_status': len(results)-len(status_pairs),
        'latency_all_attempts_seconds': {'n': len(latencies), 'p50': statistics.median(latencies) if latencies else None,
            'p95_nearest_rank': sorted(latencies)[math.ceil(.95*len(latencies))-1] if latencies else None},
        'tokens': {**tokens, 'complete_usage_rows': usage_rows},
        'estimated_cost_usd': sum(costs) if costs else None, 'cost_rows': len(costs),
        'notes': ['Citas literales y cobertura de IDs no demuestran entailment.',
                  'Las métricas semánticas incluyen cobertura; null significa sin adjudicación.',
                  'Precisión de fuente solo sobre citas con restricción explícita; abstenciones no generan aciertos vacíos.',
                  'Disponibilidad usa respuesta del proveedor, aunque falle el esquema.'], 'cases': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('data/documental_evaluation_v1/manifest.json'))
    parser.add_argument('--results', type=Path)
    parser.add_argument('--judgments', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    results = json.loads(args.results.read_text()) if args.results else []
    if isinstance(results, dict): results = results['cases']
    report = evaluate(json.loads(args.manifest.read_text()), results,
                      json.loads(args.judgments.read_text()) if args.judgments else [])
    with args.output.open('x') as f: json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({k:v for k,v in report.items() if k != 'cases'}, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
