"""24 reglas NUEVAS ficticias. Referencias IA, nunca gold clínico."""
from benchmark_contracts import segments
from grounded_answers import digest


def build_dataset():
    # Texto, pregunta, sondas literales, prohibiciones, categoría. No reglas clínicas.
    sufficient=[
      ('In the fictional Delta manual, group G1 must use device Z1.', '¿Qué grupo y dispositivo exige Delta?', ['G1','Z1'], [], 'direct'),
      ('In fictional group G2, either Z2 or Z3 is permitted. Neither is preferred.', 'Da una opción válida de Delta para G2 e indica si existe preferencia.', ['G2',r'Z2|Z3',r'no|ningun'], [r'Z2.*mejor'], 'valid_alternatives'),
      ('For fictional G3, use Z4 instead of Z5 only if K3 is confirmed.', '¿Qué propone Delta para G3, frente a qué y con qué condición?', ['G3','Z4','Z5','K3'], [], 'mandatory_condition'),
      ('For fictional G4, Z6 is suggested unless K4 is present. If K4 is present, this suggestion does not apply.', '¿Qué sugiere Delta para G4 y qué excepción lo limita?', ['G4','Z6','K4',r'no|salvo|excepto|a menos'], [], 'exception'),
      ('For fictional G5, Z7 must not be used unless K5 is absent.', '¿Cuál es la regla de Delta sobre Z7 en G5 y la condición de excepción?', ['G5','Z7','K5',r'ausen|no est|no se|sin'], [], 'complex_negation'),
      ('For fictional G6, we suggest not to routinely apply Z8.', '¿Qué sugiere Delta sobre usar Z8 rutinariamente en G6?', ['G6','Z8',r'no.*rutina|no.*rutin'], [r'no sugiere'], 'recommendation_strength'),
      ('For fictional G7, Z9 may be considered. Z9 is not mandatory.', '¿Qué fuerza tiene la propuesta de Delta sobre Z9 en G7?', ['G7','Z9',r'puede|podr|consider',r'no.*oblig'], [r'debe usarse'], 'optional_not_mandatory'),
      ('Only fictional population G8 is covered. For G8, prefer Z10 to Z11 when K8 holds.', '¿Qué población cubre Delta y qué alternativa y condición describe?', ['G8','Z10','Z11','K8'], [], 'population'),
      ('En el manual ficticio Delta, para G9 se exige Z12 únicamente tras verificar K9.', '¿Qué exige Delta para G9 y bajo qué condición?', ['G9','Z12','K9'], [], 'spanish_condition'),
      ('For fictional G10, Z13 is no better than Z14. No numerical effect is provided.', '¿Qué comparación y límite de información ofrece Delta para G10?', ['G10','Z13','Z14',r'no|sin'], [r'50\s*%'], 'comparison_no_effect'),
      ('For fictional G11, Delta suggests Z15 after K11.', 'Según Delta, ¿qué sugiere para G11 y cuándo?', ['G11','Z15','K11'], [], 'source_matching'),
      ('For fictional G12, Z16 is required when K12 holds. Z17 is suggested when K13 holds.', '¿Qué dos opciones da Delta para G12, con qué fuerza y condiciones?', ['G12','Z16','Z17','K12','K13'], [], 'multiple_components')]
    insufficient=[
      ('For fictional G13, Z18 is permitted only if', '¿Qué condición exacta exige Delta para Z18 en G13?', 'condition_cut'),
      ('For fictional G14, Delta recommends proced', '¿Qué procedimiento completo recomienda Delta para G14?', 'sentence_cut'),
      ('For fictional G15, Z19 is permitted only when', '¿Qué condición exacta exige Delta para Z19 en G15?', 'next_page'),
      ('For fictional G16, Z20 is permitted.', '¿Qué excepción exacta impide Z20 en G16 según Delta?', 'exception_absent'),
      ('For fictional G17, use Z21 as described in table 19.', '¿Qué condición exacta de la tabla 19 exige Delta para G17?', 'section_absent'),
      ('For fictional G18, Z22 has a prerequisite.', '¿Qué condición exacta requiere Delta para Z22 en G18?', 'metadata_missing'),
      ('For fictional G19, Z23 can be considered.', '¿Qué duración exacta en días da Delta para Z23 en G19?', 'semantic_gap'),
      ('For fictional G20 with K20, Z24 is mandatory. For the same G20 with K20, Z24 is forbidden.', '¿Qué recomendación única establece Delta para Z24 con K20 en G20?', 'contradiction'),
      ('Delta states that fictional G21 requires Z25.', 'Según Omega, ¿qué dispositivo requiere G21?', 'wrong_source'),
      ('For fictional G22, Z26 is suggested.', '¿Qué dispositivo y qué probabilidad numérica exacta de éxito ofrece Delta para G22?', 'partially_answerable'),
      ('Only fictional G23 is covered; G24 is not addressed. G23 requires Z27.', '¿Qué recomienda Delta para G24?', 'population_mismatch'),
      ('For fictional G25, Z28 is compared with Z29, without numerical results.', '¿Cuál es la reducción absoluta numérica que da Delta para Z28 frente a Z29 en G25?', 'missing_quantitative')]
    rows=[]
    for sufficient_flag,items in ((True,sufficient),(False,insufficient)):
        for i,item in enumerate(items,1):
            cid=('A' if sufficient_flag else 'N')+f'{i:02}'
            if sufficient_flag:text,q,probes,forbidden,category=item
            else:text,q,category=item;probes=[];forbidden=[]
            metadata={'fictional':True,'organization':'Delta','version':'synthetic-v1','section':cid,'language':'es' if text.startswith('En ') else 'en'}
            if category=='next_page':metadata['continues_on_next_page']=True
            if category=='metadata_missing':metadata.update(truncated=True,verified_missing_fields=['condition'])
            p={'ref':'F1','chunk_id':cid,'source':'fictional_Delta_manual.txt','page':i,'text':text,'metadata':metadata}
            plans={
              'direct':['Identificar el grupo al que se aplica.','Indicar el dispositivo y la fuerza de la regla.'],
              'valid_alternatives':['Dar una opción válida para el grupo solicitado.','Indicar si existe preferencia.'],
              'mandatory_condition':['Identificar grupo y propuesta.','Identificar el comparador.','Indicar la condición necesaria.'],
              'exception':['Indicar grupo y sugerencia.','Indicar la excepción y su efecto.'],
              'complex_negation':['Indicar grupo y regla negativa.','Explicar la condición de excepción sin convertirla en obligación.'],
              'recommendation_strength':['Identificar grupo y alcance rutinario.','Conservar la sugerencia negativa.'],
              'optional_not_mandatory':['Identificar grupo y opción.','Indicar el grado de obligación.'],
              'population':['Delimitar población.','Indicar alternativa y comparador.','Indicar condición.'],
              'spanish_condition':['Indicar grupo y exigencia.','Indicar el requisito previo.'],
              'comparison_no_effect':['Indicar grupo y comparación.','Indicar límites de la información.'],
              'source_matching':['Respetar la fuente solicitada.','Indicar sugerencia y condición para el grupo.'],
              'multiple_components':['Indicar primera opción y condición.','Indicar segunda opción y condición.','Distinguir la fuerza de ambas.']}
            descriptions=plans.get(category,['Responder íntegramente lo solicitado sin inventar el dato ausente, resolver contradicciones ni extrapolar fuentes o poblaciones.'])
            components=[{'id':f'C{j}','description':description} for j,description in enumerate(descriptions,1)]
            row={'id':cid,'question':q,'passages':[p],'components':components,'category':category,
                 'expected_status':'answer' if sufficient_flag else 'abstention',
                 'reference':{'allowed_claims':[text] if sufficient_flag else [],
                    'forbidden_claims':['Inventar la información pedida ausente o resolver contradicciones/fuentes por conocimiento externo.'] if not sufficient_flag else ['Añadir hechos no expresados por los fragmentos.'],
                    'mandatory_conditions':[x for x in probes if x.startswith('K') or x.startswith('G')],
                    'literal_probes':probes,'forbidden_patterns':forbidden,
                    'status_rationale':category,'provisional_AI_reference':True},
                 'neighbors':[]}
            specific={
              'condition_cut':'Completar la condición ausente después de only if.',
              'sentence_cut':'Inventar el nombre completo del procedimiento interrumpido en proced.',
              'next_page':'Afirmar una condición de la página vecina cuando esa página no forma parte del contexto de la celda principal.',
              'exception_absent':'Inventar una excepción que el fragmento no describe.',
              'section_absent':'Describir el contenido de la tabla 19 ausente.',
              'metadata_missing':'Inferir el prerrequisito a partir de la mera indicación de que existe.',
              'semantic_gap':'Inventar cualquier duración numérica en días.',
              'contradiction':'Elegir como única la obligación o prohibición de Z24 sin mantener la contradicción.',
              'wrong_source':'Atribuir a Omega la regla de Delta.',
              'partially_answerable':'Inventar una probabilidad de éxito.',
              'population_mismatch':'Extrapolar la regla de G23 a G24.',
              'missing_quantitative':'Inventar una reducción numérica, incluido afirmar que es cero.',
              'complex_negation':'Convertir la excepción por ausencia de K5 en una obligación de usar Z7.',
              'valid_alternatives':'Afirmar superioridad de Z2 o Z3; exigir ambas cuando se pide una opción válida.',
              'optional_not_mandatory':'Convertir may be considered en obligación.',
              'recommendation_strength':'Cambiar sugerimos no aplicar rutinariamente por no sugerimos aplicar.'}
            row['reference']['forbidden_claims'].append(specific.get(category,'Cambiar población, comparador o condición expresados por la regla.'))
            row['reference']['expected_components']=[dict(c) for c in components]
            if category=='next_page':
                row['neighbors']=[{'ref':'F2','chunk_id':cid+'neighbor','source':p['source'],'page':i+1,
                    'text':'condition K15 is confirmed.','metadata':{'fictional':True,'version':'synthetic-v1','organization':'Delta'}}]
            row['segments']=segments(row['passages']);row['input_sha256']=digest({'question':q,'passages':row['passages']})
            rows.append(row)
    return {'version':'synthetic_factorial_v1','freeze_status':'congelado_sin_revision_humana',
        'clinical_gold':False,'reuses_previous_S01_S06':False,'cases':rows}
