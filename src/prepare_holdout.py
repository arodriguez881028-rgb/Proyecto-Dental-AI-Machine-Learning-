"""Reserva pares sin anotaciones; no ejecuta validadores sobre la reserva."""
import csv
import hashlib
import json
import random
import re
from pathlib import Path
from collections import Counter
from query_utils import normalize_text

ROOT = Path(__file__).resolve().parent


def shingles(text):
    words = re.findall(r'\w+', normalize_text(text))
    return {tuple(words[i:i + 5]) for i in range(len(words) - 4)}


def main():
    corpus_path = ROOT / 'data/corpus_evaluation_v2.json'
    corpus = json.loads(corpus_path.read_text())
    challenge = json.loads((ROOT / 'data/challenge_dataset_v1_provisional.json').read_text())['cases']
    historical_path = ROOT / 'data/auditoria_evidencia_AD_final.csv'
    with historical_path.open(encoding='utf-8-sig', newline='') as stream:
        history = list(csv.DictReader(stream))
    used_pages = {(c['source'], int(c['page'])) for c in challenge + history}
    # Excluir página vecina reduce continuaciones y solapamientos, pero no prueba
    # independencia de secciones ni elimina duplicados semánticos bilingües.
    forbidden = {(s, p + delta) for s, p in used_pages for delta in (-1, 0, 1)}
    used_texts = [shingles(c['passage']['text']) for c in challenge] + [shingles(c['text']) for c in history]
    selected, selected_sets = [], []
    pool = [p for p in corpus if (p['source'], p['page']) not in forbidden]
    random.Random(20261205).shuffle(pool)
    selected_pages, counts = set(), Counter()
    for p in pool:
        if counts[p['source']] >= 6 or (p['source'], p['page']) in selected_pages:
            continue
        s = shingles(p['text'])
        comparisons = used_texts + selected_sets
        similarity = max((len(s & t) / len(s | t) if s | t else 1 for t in comparisons), default=0)
        if not s or similarity >= .30:
            continue
        selected_sets.append(s)
        selected_pages.add((p['source'], p['page']))
        counts[p['source']] += 1
        heading = p.get('stored_chunk_metadata', {}).get('section')
        topic = (heading or p['text'].splitlines()[0])[:130]
        selected.append({'id': f'H{len(selected)+1:03}', 'question': f'En el documento {p["source"]}, ¿qué información se presenta sobre «{topic}»?',
                         'category': 'documental_pendiente_redaccion_independiente', 'passage': p,
                         'max_5gram_jaccard': similarity, 'labels': None, 'human_verified': False})
        if len(selected) == 30:
            break
    report = {'manifest': {'status': 'reserved_unannotated_not_gold_not_evaluated', 'seed': 20261205,
                          'corpus_sha256': hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
                          'development_pages': len(used_pages), 'excluded_neighbor_distance': 1,
                          'selection': 'page_disjoint_and_5gram_jaccard_lt_0.30',
                          'semantic_duplicate_check': 'not_performed_requires_independent_review',
                          'sources': dict(counts), 'pairs': len(selected),
                          'limitations': ['Preguntas auxiliares por plantilla; requieren redacción independiente.',
                                          'Reserva por páginas, no independencia clínica o por secciones demostrada.',
                                          'Sin etiquetas; no permite medir generalización. No usada para ajustar reglas.']}, 'cases': selected}
    out = ROOT / 'data/holdout_candidates_v1.json'
    with out.open('x') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps(report['manifest'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
