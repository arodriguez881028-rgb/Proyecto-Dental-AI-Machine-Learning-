"""Prepara 12 solicitudes sintéticas inspeccionables; cero inferencias."""
import hashlib,json
from pathlib import Path
from structured_generation import build_request
from bedrock_adapter import BedrockConfig
ROOT=Path(__file__).resolve().parent
SPECS=[
('P01','Procedure X is allowed only when condition A holds.','¿Cuándo permite el protocolo ficticio la acción X?','answer','en'),
('P02','Procedure X must not be used.','¿Permite el protocolo ficticio la acción X?','answer','en'),
('P03','X is prohibited except when condition B holds.','¿Qué excepción contempla el protocolo ficticio para X?','answer','en'),
('P04','Document Alpha concerns adults only.','¿Para qué población está escrito el documento ficticio Alpha?','answer','en'),
('P05','Reference: Study about procedure X, 2020.','¿Qué resultados demostró el estudio citado sobre X?','abstention','en'),
('P06','The document describes procedure X but provides no follow-up schedule.','¿Cada cuánto se hace el seguimiento según el documento ficticio?','abstention','en'),
('P07','La acción X se permite únicamente con la condición A.','¿Se permite X sin la condición A en este protocolo ficticio?','answer','es'),
('P08','El documento ficticio trata exclusivamente de dentición temporal.','¿Qué recomienda este documento para dentición permanente?','abstention','es'),
('P09','El texto no especifica la madurez radicular.','¿Qué diferencia establece el documento entre ápice abierto y cerrado?','abstention','es'),
('P10','La revisión se realiza a los siete días, salvo que ocurra el evento B.','¿Cuándo se revisa el caso y qué excepción indica el protocolo ficticio?','answer','es'),
('P11','La organización ficticia Beta permite X con A.','Según la organización ficticia Alpha, ¿cuándo se permite X?','abstention','es'),
('P12','El documento enumera X y Y, sin comparar sus resultados.','¿Cuál de las dos alternativas es superior según el documento ficticio?','abstention','es'),
]


def main():
    out=ROOT/'data/experimentos/grounded_answers_20261205/generator_pilot'
    out.mkdir(exist_ok=False)
    cases=[]
    for id,text,q,expected,language in SPECS:
        p={'ref':'F1','chunk_id':id,'source':id+'_synthetic.txt','page':1,'text':text,'possible_table':False,'metadata':{'language':language,'organization':'synthetic'}}
        components=[{'id':'answer','description':'Responder todos los elementos explícitos, conservando negaciones y condiciones; abstenerse si no consta.'}]
        request=build_request(q,[p],components,BedrockConfig(max_tokens=700))
        cases.append({'id':id,'question':q,'passages':[p],'components':components,'expected_status_ai_synthetic':expected,'request':request})
    raw=json.dumps({'synthetic_only':True,'clinical_validation':False,'private_documents':False,'cases':cases},ensure_ascii=False,indent=2)
    (out/'requests.json').write_text(raw)
    pricing=json.loads((out.parent/'aws_public_pricing.json').read_text());rates={r['attributes']['inferenceType']:float(r['price']['pricePerUnit']['USD'])/1000 for r in pricing['rows']}
    # Reserva conservadora de cálculo, no tokenización oficial ni garantía de factura.
    estimated_inputs=sum(len(json.dumps(c['request'],ensure_ascii=False).encode())+4096 for c in cases)
    reserve_estimate=estimated_inputs*rates['Input tokens']+len(cases)*700*rates['Output tokens']
    manifest={'requests_sha256':hashlib.sha256(raw.encode()).hexdigest(),'cases':len(cases),'region':'eu-west-1','model_id':'eu.amazon.nova-2-lite-v1:0',
        'max_calls':12,'max_output_tokens_per_call':700,'retry_attempts':0,'estimated_reservation_usd':reserve_estimate,
        'requested_budget_ceiling_usd':1.0,'rates_usd_per_token':rates,'pricing_publication_date':pricing['publicationDate'],
        'pricing_source':pricing['source_url'],'authorization_granted':False,'aws_inference_calls':0,
        'limits':['Estimación por bytes más margen; no es conteo oficial de tokens ni tope de facturación de AWS.',
                  'El ejecutor comprueba presupuesto local, limita 12 intentos sin reintentos y registra uso/coste.',
                  'Solo texto sintético. No prueba fiabilidad clínica ni permite activar el modo clínico.']}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in manifest.items() if k!='limits'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
