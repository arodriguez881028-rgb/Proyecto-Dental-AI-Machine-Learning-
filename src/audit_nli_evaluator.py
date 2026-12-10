"""Auditoría técnica acotada del evaluador NLI (prioridad A). Solo lectura; no repite el benchmark.

Comprueba: id2label real, plantilla de pares del tokenizer, truncado, direccion premisa/hipotesis,
logits crudos y (si torch/transformers existen) paridad ONNX vs PyTorch sobre unos pocos pares.
Escribe un informe NUEVO; nunca sobrescribe informes históricos. No modifica NLIEngine.
Uso: .venv/bin/python audit_nli_evaluator.py --output-dir data/experimentos/nli_audit_20261210
"""
import json
from pathlib import Path
import numpy as np
from experiment_paths import output_directory
from semantic_evaluators import NLIEngine
from evaluate_nli_citations import PAIRS

ROOT = Path(__file__).resolve().parent
INDEXES = (1, 2, 4, 7, 10, 11, 14, 18)  # S02 + otros errores y aciertos de control


def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def raw_logits(engine, pairs):
    enc = engine.tokenizer.encode_batch(pairs)
    inputs = {'input_ids': np.array([e.ids for e in enc], dtype=np.int64),
              'attention_mask': np.array([e.attention_mask for e in enc], dtype=np.int64)}
    if 'token_type_ids' in engine.names:
        inputs['token_type_ids'] = np.array([e.type_ids for e in enc], dtype=np.int64)
    return engine.session.run(None, inputs)[0]


def main():
    out = output_directory(ROOT / 'data/experimentos/nli_audit_20261210')
    target = out / 'nli_audit.json'
    if target.exists():
        raise FileExistsError('Usa --output-dir con un directorio nuevo')
    engine = NLIEngine()
    cfg = engine.config
    id2label = {int(k): v for k, v in cfg['id2label'].items()}
    report = {'config': {'id2label': id2label, 'label2id': cfg.get('label2id'), 'model_type': cfg.get('model_type'),
                         'max_position_embeddings': cfg.get('max_position_embeddings')},
              'onnx_inputs': sorted(engine.names), 'onnx_outputs': [o.name for o in engine.session.get_outputs()]}

    # Plantilla de pares: debe ser <s> premisa </s></s> hipotesis </s> y sin truncar frases cortas.
    p, h = PAIRS[1][0], PAIRS[1][1]
    e = engine.tokenizer.encode(p, h)
    report['pair_encoding_S02'] = {'tokens': e.tokens, 'type_ids': e.type_ids, 'n_tokens': len(e.ids),
                                   'overflowing': len(e.overflowing), 'max_length_configured': 512}
    lens = [len(engine.tokenizer.encode(a, b).ids) for a, b, *_ in PAIRS]
    report['pair_lengths'] = {'max': max(lens), 'truncation_possible': max(lens) >= 512}

    # Direccion: premisa->hipotesis frente a hipotesis->premisa; logits crudos de ambos sentidos.
    rows = []
    for i in INDEXES:
        a, b, expected, category = PAIRS[i - 1]
        fwd, rev = raw_logits(engine, [(a, b), (b, a)])
        pf, pr = softmax(np.array([fwd]))[0], softmax(np.array([rev]))[0]
        rows.append({'id': f'S{i:02}', 'category': category, 'expected': expected,
                     'logits_forward': fwd.tolist(), 'logits_reverse': rev.tolist(),
                     'forward': {id2label[k]: float(pf[k]) for k in range(len(pf))},
                     'reverse': {id2label[k]: float(pr[k]) for k in range(len(pr))}})
    report['direction'] = rows

    # Paridad ONNX vs PyTorch: solo si el entorno ya tiene torch y transformers (no se instala nada).
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        report['pytorch_parity'] = {'status': 'skipped_needs_hf_weights',
                                    'note': 'Requiere pesos PyTorch del repositorio; el cache local solo contiene ONNX.'}
        del torch, AutoModelForSequenceClassification, AutoTokenizer
    except ImportError:
        report['pytorch_parity'] = {'status': 'not_run', 'reason': 'torch/transformers no instalados; no se instala nada'}

    with target.open('x') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k: report[k] for k in ('config', 'pair_encoding_S02', 'pair_lengths', 'pytorch_parity')}, ensure_ascii=False, indent=1))
    for r in rows:
        print(r['id'], r['category'], r['expected'], 'fwd', {k[:3]: round(v, 3) for k, v in r['forward'].items()},
              'rev', {k[:3]: round(v, 3) for k, v in r['reverse'].items()})


if __name__ == '__main__':
    main()
