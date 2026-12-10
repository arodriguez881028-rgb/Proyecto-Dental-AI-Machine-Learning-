"""Prueba de relaciones declarativas y citas, exclusivamente sintética."""
import hashlib,json,resource
from pathlib import Path
from time import perf_counter
from collections import Counter
from semantic_evaluators import NLIEngine
from citation_utils import validate_citations_semantic
ROOT=Path(__file__).resolve().parent
# No son guías clínicas: reglas de un protocolo ficticio para probar lenguaje.
PAIRS=[
('El centro abre los lunes.','Los lunes el centro está abierto.','entailment','parafrasis'),
('El centro está cerrado los lunes.','El centro abre los lunes.','contradiction','antonimia'),
('La revisión ocurre después de la intervención X.','Primero ocurre la intervención X y después la revisión.','entailment','orden'),
('La revisión ocurre antes de la intervención X.','La revisión ocurre después de la intervención X.','contradiction','orden_invertido'),
('El protocolo ficticio no recomienda X.','X no se aconseja en el protocolo ficticio.','entailment','negacion_conservada'),
('El protocolo ficticio no recomienda X.','El protocolo ficticio recomienda X.','contradiction','negacion_omitida'),
('X se permite solo si se cumple la condición A.','X se permite sin cumplir la condición A.','contradiction','condicion'),
('La intervención X se permite únicamente con A.','A es necesario para permitir la intervención X.','entailment','condicion_parafraseada'),
('El protocolo se refiere exclusivamente a adultos.','El protocolo se refiere exclusivamente a niños.','contradiction','poblacion'),
('El documento se centra en dientes temporales.','El documento trata de la dentición de leche.','entailment','denticion'),
('El documento prohíbe X salvo en la excepción B.','El documento prohíbe X sin excepciones.','contradiction','excepcion_eliminada'),
('La excepción B permite realizar X.','X puede realizarse en la excepción B.','entailment','excepcion_conservada'),
('El documento pertenece a la organización ficticia Alfa.','El documento pertenece a la organización ficticia Beta.','contradiction','fuente_incorrecta'),
('El control está programado a los siete días.','El control se programa después de una semana.','entailment','parafrasis_temporal'),
('El control está programado a los siete días.','El control se programa al día siguiente.','contradiction','numero'),
('The clinic does not offer procedure X.','Procedure X is not available at the clinic.','entailment','ingles'),
('The clinic does not offer procedure X.','The clinic offers procedure X.','contradiction','ingles_negacion'),
('La guía describe X.','La guía indica qué hacer con Y.','neutral','no_fundamentada'),
('El documento menciona una revisión.','El documento explica el coste de la revisión.','neutral','ausencia_evidencia'),
('Se cita un estudio sobre intervención X.','El estudio demuestra que X mejora todos los resultados.','neutral','bibliografia'),
]


def main():
    from experiment_paths import output_directory
    output_dir=output_directory(ROOT/'data/experimentos/semantic_20261205')
    if (output_dir/'nli_citations.json').exists():raise FileExistsError('Usa --output-dir con un directorio nuevo')
    t=perf_counter();engine=NLIEngine();load=perf_counter()-t;rows=[]
    for i,(premise,claim,label,category) in enumerate(PAIRS,1):
        t=perf_counter();scores=engine.relation(premise,claim)
        p={'ref':'F1','page':1,'source':'synthetic_protocol.txt','text':premise}
        audit=validate_citations_semantic(claim+' [F1, p. 1]',[p],engine)
        rows.append({'id':f'S{i:02}','premise':premise,'claim':claim,'expected_relation':label,'category':category,
                     'scores':scores,'predicted_relation':max(scores,key=scores.get),'citation_audit':audit,'latency_ms':(perf_counter()-t)*1000})
    contradiction=[r for r in rows if r['expected_relation']=='contradiction']
    unsafe=[r for r in rows if r['expected_relation']!='entailment' and r['citation_audit']['valid_experimental']]
    positives=[r for r in rows if r['expected_relation']=='entailment']
    summary={'n':len(rows),'nli_relation_accuracy_synthetic':sum(r['predicted_relation']==r['expected_relation'] for r in rows)/len(rows),
             'contradictions_n':len(contradiction),'contradiction_recall':sum(r['predicted_relation']=='contradiction' for r in contradiction)/len(contradiction),
             'unsafe_citation_acceptances':len(unsafe),'unsafe_ids':[r['id'] for r in unsafe],
             'supported_paraphrases_accepted':sum(r['citation_audit']['valid_experimental'] for r in positives),'supported_paraphrases_n':len(positives),
             'load_seconds':load,'peak_process_rss_bytes_macos':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    report={'summary':summary,'cases':rows,'synthetic_only':True,'clinical_validation':False,'auto_authorization':False,
            'module_sha256':{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['citation_utils.py','semantic_evaluators.py','evaluate_nli_citations.py']}}
    with (output_dir/'nli_citations.json').open('x') as stream:json.dump(report,stream,ensure_ascii=False,indent=2)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
