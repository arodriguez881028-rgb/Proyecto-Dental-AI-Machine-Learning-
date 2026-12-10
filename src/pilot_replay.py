"""Lectura exclusiva de artefactos sintéticos históricos; sin cliente remoto."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PILOT=ROOT/'data/experimentos/grounded_answers_20261205/generator_pilot'


def load_replay(folder=PILOT):
    folder=Path(folder)
    requests=json.loads((folder/'requests.json').read_text())
    if requests.get('synthetic_only') is not True or requests.get('private_documents') is not False:
        raise ValueError('Replay limitado al piloto sintético histórico')
    aggregate=json.loads((folder/'aggregate_analysis.json').read_text())
    results=json.loads((folder/'results.json').read_text())['cases']
    results += [json.loads((folder/'second_case_diagnostic.json').read_text())]
    results += json.loads((folder/'continuation_results.json').read_text())['cases']
    by_id={r['id']:r for r in results}
    if len(by_id)!=12 or len(results)!=12:raise ValueError('Historial incompleto o duplicado')
    return {'summary':aggregate['summary'],'cases':[{**c,'recorded_result':by_id[c['id']]} for c in requests['cases']]}


def show_replay(st):
    st.subheader('Piloto sintético · reproducción de resultados guardados')
    st.caption('Archivo del 5 de diciembre de 2026. Textos ficticios, sin validación clínica. Esta vista no ejecuta inferencia.')
    try:
        data=load_replay()
    except (OSError,ValueError,KeyError):
        st.warning('No se encuentran todos los artefactos locales del piloto.');return
    st.write('12 intentos · 11 respuestas del proveedor · 5 respuestas con afirmaciones · 6 abstenciones · 1 error de acceso.')
    st.write('Coste estimado registrado: 0,0098648 USD · p50: 1,330 s · p95 empírico: 2,478 s.')
    case_id=st.selectbox('Caso sintético archivado',[c['id'] for c in data['cases']],key='pilot-replay-case')
    c=next(c for c in data['cases'] if c['id']==case_id);r=c['recorded_result']
    st.text(c['question'])
    for p in c['passages']:
        st.caption(f"[{p['ref']}] Fuente ficticia: {p['source']} · página {p['page']} · {p['metadata'].get('language')}")
        st.text(p['text'])
    if r.get('error'):
        st.warning('Error registrado: '+r['error']+'. Causa inicial no confirmada; el intento no se repitió.')
    elif r.get('payload',{}).get('status')=='abstention':
        st.info('Abstención registrada: '+r['payload']['abstention_reason'])
    else:
        for claim in r.get('payload',{}).get('claims',[]):
            st.text(claim['text_es'])
            for s in claim['evidence']:st.code(f"[{s['ref']}] {s['quote']}",language=None)
    st.caption('La coincidencia sintética y las citas literales no acreditan fidelidad clínica general. Revisión humana pendiente.')
