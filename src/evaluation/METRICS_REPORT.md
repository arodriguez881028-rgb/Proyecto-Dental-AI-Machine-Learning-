# Dental AI — evaluación integral offline

Fecha de corte: 6 de diciembre de 2026. **No existe una precisión clínica global demostrada.** La evaluación describe concordancia con referencias de desarrollo, estructura y utilidad documental en muestras limitadas. Cero inferencias nuevas, cero llamadas AWS, cero modificaciones del corpus/índices, históricos, referencias, guardas o ReviewStore. Holdout protegido no abierto ni evaluado. No se crearon commits ni se publicó el repositorio.

## Resultado ejecutivo

Haiku 4.5 nativo produce 24/24 salidas con esquema válido en el experimento documental final. Sin embargo, solo 4/12 Oracle y 6/12 Retrieved cumplen el contrato completo. El contenido es completo y fundamentado en 6/8 positivos originales en ambas condiciones, pero los positivos utilizables son 0/8 y 1/9 respectivamente. Retrieved E12 pasa a ser respondible por evidencia adicional; no se presenta 7/9 como mejora directa sobre 6/8.

La recuperación final obtiene Hit@3 8/8, MRR 7,5/8 = 0,9375, recall de segmentos seleccionados 9/9 y componentes disponibles 20/20 en los ocho positivos originales. **El principal límite observado está en el contrato de referencias/citas y en la completitud, con una abstención innecesaria; no en la falta de recuperación para esos ocho casos.** La interpretación corresponde a una publicación y a referencias provisionales IA.

## Definiciones y unidades

Clase positiva de suficiencia: evidencia suficiente para responder. Clase negativa: insuficiente. Unknown/clarification se mantienen como no decisión y se excluyen de la matriz selectiva, con cobertura visible; el recall global con abstención cuenta oportunidades positivas no satisfechas sin convertir unknown en una etiqueta negativa. La detección histórica de incompatibilidad es otra tarea y declara su propia clase positiva.

- Accuracy=(TP+TN)/N decidido. Precision=TP/(TP+FP). Recall=TP/(TP+FN). Specificity=TN/(TN+FP).
- F1=2TP/(2TP+FP+FN). F2=5TP/(5TP+4FN+FP). Balanced Accuracy=(Recall+Specificity)/2. MCC=(TP·TN−FP·FN)/√[(TP+FP)(TP+FN)(TN+FP)(TN+FN)]. FPR=FP/(FP+TN), FNR=FN/(FN+TP), NPV=TN/(TN+FN). Denominadores degenerados devuelven NA, incluso MCC.
- Cobertura de decisión=N decidido/N observado; unknown rate=N sin decisión/N. Selective risk de clasificación=(FP+FN)/N decidido. Clasificar sufficient no autoriza generación: históricamente la guarda mantiene cero autorizaciones clínicas.
- Answer rate=N respuestas/N; correct abstention=TN/(TN+FP); incorrect abstention=FN/(TP+FN); false answer=FP/(TN+FP); abstention precision=TN/(TN+FN); abstention recall=TN/(TN+FP); abstention F1=2TN/(2TN+FN+FP). Responder a una pregunta respondible no prueba corrección del contenido.
- Cobertura útil=positivos contestados completos/fundamentados/N consultas. Selective accuracy de contenido=positivos contestados completos/fundamentados/N respuestas emitidas. Selective risk de contenido=errores de contenido o respuesta a negativos/N respuestas emitidas. Solo se calcula con juicios completos de las respuestas emitidas. La tabla de distribución añade una categoría explícita sin juicio cuando falta revisión de contenido.
- Precision@K=unidades anotadas distintas recuperadas/K; Recall@K=unidades anotadas recuperadas/total de referencia; Hit@K=consultas con ≥1 referencia encontrada/N. MRR@K=media del inverso del primer rango relevante, truncado a K. AP@K=Σ precision en posiciones relevantes / total de unidades relevantes anotadas; MAP@K=media de AP@K. nDCG@K usa relevancia **binaria**, descuento log2(rango+1) y ranking ideal de min(K, referencias). Sin etiquetas graduadas no se inventan grados.
- Unidades distintas: documento, página en posiciones de chunks y segmento. Una página solo aporta crédito una vez; no anotado significa sin crédito, sin afirmar irrelevancia. Los juicios son incompletos, por lo que las métricas describen recuperación de las referencias seleccionadas. No se deduce chunk relevance de una etiqueta de página. Redundancia por página=1−páginas distintas/fragmentos devueltos; no mide redundancia semántica. Diversidad documental=fuentes distintas por consulta. Cobertura documental=fuentes de referencia recuperadas/fuentes anotadas. Los casos sin resultados reciben cero hits; @10 es NA donde solo existen cinco posiciones guardadas.
- JSON validity=objetos JSON originales estrictos válidos/respuestas recibidas; en Tool Use, cumplimiento de estructura en argumentos nativos, no JSON textual inventado. Schema compliance=salidas conformes al esquema/respuestas recibidas. Contract compliance=contrato completo válido/respuestas recibidas. Availability=respuestas obtenidas/intentos. Provider errors=fallos proveedor/intentos; rechazo de contrato no es error de proveedor.
- Faithfulness de P2=afirmaciones plenamente respaldadas/afirmaciones con juicio; relevance=afirmaciones pertinentes/afirmaciones con juicio; completeness=hechos requeridos cubiertos/hechos de referencia evaluados; unsupported/contradiction=afirmaciones con esa relación/afirmaciones juzgadas. Son juicios IA archivados. Completitud final se mide también por respuesta y componente, nunca se mezcla con hechos P2.
- Cita existente=cita con evidencia presente; resoluble=ref exacta en registro; exacta=quote literal en el texto de esa ref; pertinente=responde a la pregunta; respaldo semántico=el texto citado sostiene la afirmación. Las tres últimas condiciones semánticas no se deducen de una cita resoluble. Precisión semántica P2=enlaces citados respaldados/enlaces juzgados. Cita literal en cualquier contexto es solo diagnóstico. El backend no recibe crédito como generación de citas del modelo.
- Preservación de condiciones/negaciones P2=grupos conservados/grupos evaluados. Sin anotación exhaustiva no se calculan tasas generales de incertidumbre o fuerza de recomendación. Respuesta utilizable=contenido completo/fundamentado Y contrato; E2E documental=positivo utilizable O abstención con estado, motivo íntegro y contrato. No equivale a aprobación clínica.

Todos los CSV largos conservan valor, numerador, denominador, N, unidad, referencia, faltantes, exclusiones y limitación. Para medias, el numerador es la suma de valores por consulta y el denominador su N; F1/F2 usan denominadores algebraicos y N separado. Wilson se aplica a proporciones binarias; no a F1, MCC o medias de ranking. Los IC son descriptivos: no corrigen dependencia por pregunta/documento, ni legitiman extrapolación clínica.

## Clasificación y suficiencia

| dataset | model | metric | value | numerator | denominator | sample_size | reference_type |
| --- | --- | --- | --- | --- | --- | --- | --- |
| challenge150_suficiencia | A_conservative | decision_coverage | 0.0 | 0.0 | 150.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | A_conservative | precision | NA | 0.0 | 0.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | A_conservative | recall_sensitivity | NA | 0.0 | 0.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | A_conservative | accuracy | NA | 0.0 | 0.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | A_conservative | F1 | NA | 0.0 | 0.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | A_conservative | global_positive_recall_with_unknown_abstention | 0.0 | 0.0 | 51.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | B_components | decision_coverage | 0.18 | 27.0 | 150.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | B_components | precision | 0.5 | 1.0 | 2.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | B_components | recall_sensitivity | 0.1111111111111111 | 1.0 | 9.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | B_components | accuracy | 0.6666666666666666 | 18.0 | 27.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | B_components | F1 | 0.18181818181818182 | 2.0 | 11.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | B_components | global_positive_recall_with_unknown_abstention | 0.0196078431372549 | 1.0 | 51.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | C_local_judge | decision_coverage | 1.0 | 150.0 | 150.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | C_local_judge | precision | 0.25609756097560976 | 21.0 | 82.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | C_local_judge | recall_sensitivity | 0.4117647058823529 | 21.0 | 51.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | C_local_judge | accuracy | 0.3933333333333333 | 59.0 | 150.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | C_local_judge | F1 | 0.3157894736842105 | 42.0 | 133.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | C_local_judge | global_positive_recall_with_unknown_abstention | 0.4117647058823529 | 21.0 | 51.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | D_hybrid | decision_coverage | 0.7 | 105.0 | 150.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | D_hybrid | precision | 0.5675675675675675 | 21.0 | 37.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | D_hybrid | recall_sensitivity | 0.4117647058823529 | 21.0 | 51.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | D_hybrid | accuracy | 0.5619047619047619 | 59.0 | 105.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | D_hybrid | F1 | 0.4772727272727273 | 42.0 | 88.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| challenge150_suficiencia | D_hybrid | global_positive_recall_with_unknown_abstention | 0.4117647058823529 | 21.0 | 51.0 | 150.0 | provisional IA; sin revisión humana de salidas |
| human13_suficiencia | conservative | decision_coverage | 0.0 | 0.0 | 13.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_suficiencia | conservative | precision | NA | 0.0 | 0.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_suficiencia | conservative | recall_sensitivity | NA | 0.0 | 0.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_suficiencia | conservative | accuracy | NA | 0.0 | 0.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_suficiencia | conservative | F1 | NA | 0.0 | 0.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_suficiencia | conservative | global_positive_recall_with_unknown_abstention | 0.0 | 0.0 | 10.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_suficiencia | experimental_components | decision_coverage | 0.38461538461538464 | 5.0 | 13.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_suficiencia | experimental_components | precision | NA | 0.0 | 0.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_suficiencia | experimental_components | recall_sensitivity | 0.0 | 0.0 | 4.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_suficiencia | experimental_components | accuracy | 0.2 | 1.0 | 5.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_suficiencia | experimental_components | F1 | 0.0 | 0.0 | 4.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_suficiencia | experimental_components | global_positive_recall_with_unknown_abstention | 0.0 | 0.0 | 10.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_suficiencia | nova_archived | decision_coverage | 1.0 | 3.0 | 3.0 | 3.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_suficiencia | nova_archived | precision | 1.0 | 3.0 | 3.0 | 3.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_suficiencia | nova_archived | recall_sensitivity | 1.0 | 3.0 | 3.0 | 3.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_suficiencia | nova_archived | accuracy | 1.0 | 3.0 | 3.0 | 3.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_suficiencia | nova_archived | F1 | 1.0 | 6.0 | 6.0 | 3.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_suficiencia | nova_archived | global_positive_recall_with_unknown_abstention | 1.0 | 3.0 | 3.0 | 3.0 | humana, primer pase de suficiencia; salidas no revisadas |
| P0_24/all_preregistered | Nova2 | decision_coverage | 1.0 | 24.0 | 24.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| P0_24/all_preregistered | Nova2 | precision | 0.9166666666666666 | 11.0 | 12.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| P0_24/all_preregistered | Nova2 | recall_sensitivity | 1.0 | 11.0 | 11.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| P0_24/all_preregistered | Nova2 | accuracy | 0.9583333333333334 | 23.0 | 24.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| P0_24/all_preregistered | Nova2 | F1 | 0.9565217391304348 | 22.0 | 23.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| P0_24/all_preregistered | Nova2 | global_positive_recall_with_unknown_abstention | 1.0 | 11.0 | 11.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| P0_24/all_preregistered | conservador | decision_coverage | 0.0 | 0.0 | 24.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| P0_24/all_preregistered | conservador | precision | NA | 0.0 | 0.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| P0_24/all_preregistered | conservador | recall_sensitivity | NA | 0.0 | 0.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| P0_24/all_preregistered | conservador | accuracy | NA | 0.0 | 0.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| P0_24/all_preregistered | conservador | F1 | NA | 0.0 | 0.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| P0_24/all_preregistered | conservador | global_positive_recall_with_unknown_abstention | 0.0 | 0.0 | 11.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| P0_24/all_preregistered | componentes | decision_coverage | 0.08333333333333333 | 2.0 | 24.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| P0_24/all_preregistered | componentes | precision | NA | 0.0 | 0.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| P0_24/all_preregistered | componentes | recall_sensitivity | 0.0 | 0.0 | 1.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| P0_24/all_preregistered | componentes | accuracy | 0.5 | 1.0 | 2.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| P0_24/all_preregistered | componentes | F1 | 0.0 | 0.0 | 1.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| P0_24/all_preregistered | componentes | global_positive_recall_with_unknown_abstention | 0.0 | 0.0 | 11.0 | 24.0 | mixta preregistrada: reglas sintéticas y extractos documentales IA |
| final12_oracle | Haiku4.5_native_JSON | decision_coverage | 1.0 | 12.0 | 12.0 | 12.0 | provisional IA; sin revisión humana de salidas |
| final12_oracle | Haiku4.5_native_JSON | precision | 1.0 | 8.0 | 8.0 | 12.0 | provisional IA; sin revisión humana de salidas |
| final12_oracle | Haiku4.5_native_JSON | recall_sensitivity | 1.0 | 8.0 | 8.0 | 12.0 | provisional IA; sin revisión humana de salidas |
| final12_oracle | Haiku4.5_native_JSON | accuracy | 1.0 | 12.0 | 12.0 | 12.0 | provisional IA; sin revisión humana de salidas |
| final12_oracle | Haiku4.5_native_JSON | F1 | 1.0 | 16.0 | 16.0 | 12.0 | provisional IA; sin revisión humana de salidas |
| final12_oracle | Haiku4.5_native_JSON | global_positive_recall_with_unknown_abstention | 1.0 | 8.0 | 8.0 | 12.0 | provisional IA; sin revisión humana de salidas |
| final12_retrieved | Haiku4.5_native_JSON | decision_coverage | 1.0 | 12.0 | 12.0 | 12.0 | provisional IA; sin revisión humana de salidas |
| final12_retrieved | Haiku4.5_native_JSON | precision | 1.0 | 8.0 | 8.0 | 12.0 | provisional IA; sin revisión humana de salidas |
| final12_retrieved | Haiku4.5_native_JSON | recall_sensitivity | 0.8888888888888888 | 8.0 | 9.0 | 12.0 | provisional IA; sin revisión humana de salidas |
| final12_retrieved | Haiku4.5_native_JSON | accuracy | 0.9166666666666666 | 11.0 | 12.0 | 12.0 | provisional IA; sin revisión humana de salidas |
| final12_retrieved | Haiku4.5_native_JSON | F1 | 0.9411764705882353 | 16.0 | 17.0 | 12.0 | provisional IA; sin revisión humana de salidas |
| final12_retrieved | Haiku4.5_native_JSON | global_positive_recall_with_unknown_abstention | 0.8888888888888888 | 8.0 | 9.0 | 12.0 | provisional IA; sin revisión humana de salidas |
| human13_local_generation | Qwen3:1.7B | decision_coverage | 1.0 | 13.0 | 13.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_local_generation | Qwen3:1.7B | precision | NA | 0.0 | 0.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_local_generation | Qwen3:1.7B | recall_sensitivity | 0.0 | 0.0 | 10.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_local_generation | Qwen3:1.7B | accuracy | 0.23076923076923078 | 3.0 | 13.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_local_generation | Qwen3:1.7B | F1 | 0.0 | 0.0 | 10.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_local_generation | Qwen3:1.7B | global_positive_recall_with_unknown_abstention | 0.0 | 0.0 | 10.0 | 13.0 | humana, primer pase de suficiencia; salidas no revisadas |

Acuerdo de comprensión de consultas (membresía histórica y coincidencia exacta de conjunto separadas):

| dataset | model | metric | value | numerator | denominator |
| --- | --- | --- | --- | --- | --- |
| query_new24 | baseline | topic_agreement_historical | 0.6666666666666666 | 16.0 | 24.0 |
| query_new24 | baseline | topic_exact_set_agreement | 0.625 | 15.0 | 24.0 |
| query_new24 | NLI | topic_agreement_historical | 0.20833333333333334 | 5.0 | 24.0 |
| query_new24 | NLI | topic_exact_set_agreement | 0.20833333333333334 | 5.0 | 24.0 |
| query_new24 | Qwen | topic_agreement_historical | 0.625 | 15.0 | 24.0 |
| query_new24 | Qwen | topic_exact_set_agreement | 0.5416666666666666 | 13.0 | 24.0 |
| query_new24 | Nova2 | topic_agreement_historical | 0.9583333333333334 | 23.0 | 24.0 |
| query_new24 | Nova2 | topic_exact_set_agreement | 0.9166666666666666 | 22.0 | 24.0 |
| query_new24 | baseline_Qwen_merge | topic_agreement_historical | 0.7916666666666666 | 19.0 | 24.0 |

Intervalos Wilson de tasas finales (descriptivos, sin corregir dependencia):

| dataset | metric | numerator | denominator | ci95_low | ci95_high |
| --- | --- | --- | --- | --- | --- |
| final12_oracle | correct_abstention_rate | 4.0 | 4.0 | 0.5101091635454027 | 1.0 |
| final12_oracle | contract_compliance | 4.0 | 12.0 | 0.13812009109121315 | 0.6093779111272004 |
| final12_oracle | usable_positive_rate | 0.0 | 8.0 | 0.0 | 0.32440756488388023 |
| final12_retrieved | correct_abstention_rate | 3.0 | 3.0 | 0.4385029682449546 | 1.0 |
| final12_retrieved | contract_compliance | 6.0 | 12.0 | 0.2537815976337061 | 0.7462184023662939 |
| final12_retrieved | usable_positive_rate | 1.0 | 9.0 | 0.019890887638544907 | 0.434999705576656 |

En challenge150, las matrices A–D son selectivas. El híbrido D decide 105/150 (70%); su precision es 21/37, recall selectivo 21/51 y F1 42/88, mientras el recall de positivos sobre todo el challenge es 21/51. No se publicita el recall selectivo omitiendo la cobertura. Qwen juez C decide 150/150 y tiene 21 TP, 61 FP, 38 TN y 30 FN. El conservador A no decide: accuracy selectiva NA, no 66%.

La referencia humana contiene 13 casos, 10 suficientes y 3 negativos; Nova archivado solo cubre 3 positivos y ningún negativo. No admite estimar especificidad, ni compararlo sobre 3 casos contra Qwen sobre 13 como si fuera el mismo benchmark. El informe de scikit-learn se exporta en classification_reports.json, con indefinidos como null.

## Recuperación

| dataset | model | metric | value | numerator | denominator |
| --- | --- | --- | --- | --- | --- |
| independent22_pages | A | hit_rate@3 | 0.7272727272727273 | 16.0 | 22.0 |
| independent22_pages | A | precision@5 | 0.16363636363636364 | 3.6 | 22.0 |
| independent22_pages | A | recall@5 | 0.712121212121212 | 15.666666666666666 | 22.0 |
| independent22_pages | A | hit_rate@5 | 0.7727272727272727 | 17.0 | 22.0 |
| independent22_pages | A | MRR@5 | 0.5772727272727273 | 12.7 | 22.0 |
| independent22_pages | A | MAP@5 | 0.5280303030303031 | 11.616666666666667 | 22.0 |
| independent22_pages | A | nDCG@5 | 0.5870033159711854 | 12.914072951366078 | 22.0 |
| independent22_pages | B | hit_rate@3 | 0.7272727272727273 | 16.0 | 22.0 |
| independent22_pages | B | precision@5 | 0.15454545454545457 | 3.4000000000000004 | 22.0 |
| independent22_pages | B | recall@5 | 0.6666666666666666 | 14.666666666666666 | 22.0 |
| independent22_pages | B | hit_rate@5 | 0.7272727272727273 | 16.0 | 22.0 |
| independent22_pages | B | MRR@5 | 0.5681818181818182 | 12.5 | 22.0 |
| independent22_pages | B | MAP@5 | 0.5189393939393939 | 11.416666666666666 | 22.0 |
| independent22_pages | B | nDCG@5 | 0.5694190974605244 | 12.527220144131537 | 22.0 |
| independent22_pages | C | hit_rate@3 | 0.7272727272727273 | 16.0 | 22.0 |
| independent22_pages | C | precision@5 | 0.16363636363636364 | 3.6 | 22.0 |
| independent22_pages | C | recall@5 | 0.712121212121212 | 15.666666666666666 | 22.0 |
| independent22_pages | C | hit_rate@5 | 0.7727272727272727 | 17.0 | 22.0 |
| independent22_pages | C | MRR@5 | 0.5924242424242424 | 13.033333333333333 | 22.0 |
| independent22_pages | C | MAP@5 | 0.5431818181818181 | 11.95 | 22.0 |
| independent22_pages | C | nDCG@5 | 0.5989060208413179 | 13.175932458508994 | 22.0 |
| independent22_pages | D | hit_rate@3 | 0.6818181818181818 | 15.0 | 22.0 |
| independent22_pages | D | precision@5 | 0.2 | 4.4 | 22.0 |
| independent22_pages | D | recall@5 | 0.8181818181818182 | 18.0 | 22.0 |
| independent22_pages | D | hit_rate@5 | 0.8181818181818182 | 18.0 | 22.0 |
| independent22_pages | D | MRR@5 | 0.5340909090909091 | 11.75 | 22.0 |
| independent22_pages | D | MAP@5 | 0.5242424242424243 | 11.533333333333333 | 22.0 |
| independent22_pages | D | nDCG@5 | 0.6016697869543675 | 13.236735312996084 | 22.0 |
| final_original8_segments | FTS5 | hit_rate@3 | 0.25 | 2.0 | 8.0 |
| final_original8_segments | FTS5 | precision@5 | 0.07500000000000001 | 0.6000000000000001 | 8.0 |
| final_original8_segments | FTS5 | recall@5 | 0.375 | 3.0 | 8.0 |
| final_original8_segments | FTS5 | hit_rate@5 | 0.375 | 3.0 | 8.0 |
| final_original8_segments | FTS5 | MRR@5 | 0.28125 | 2.25 | 8.0 |
| final_original8_segments | FTS5 | MAP@5 | 0.28125 | 2.25 | 8.0 |
| final_original8_segments | FTS5 | nDCG@5 | 0.3038345697591741 | 2.430676558073393 | 8.0 |
| final_original8_segments | embedding | hit_rate@3 | 1.0 | 8.0 | 8.0 |
| final_original8_segments | embedding | precision@5 | 0.225 | 1.8 | 8.0 |
| final_original8_segments | embedding | recall@5 | 1.0 | 8.0 | 8.0 |
| final_original8_segments | embedding | hit_rate@5 | 1.0 | 8.0 | 8.0 |
| final_original8_segments | embedding | MRR@5 | 0.8125 | 6.5 | 8.0 |
| final_original8_segments | embedding | MAP@5 | 0.7916666666666666 | 6.333333333333333 | 8.0 |
| final_original8_segments | embedding | nDCG@5 | 0.85156375623282 | 6.81251004986256 | 8.0 |
| final_original8_segments | RRF_archived_candidates | hit_rate@3 | 1.0 | 8.0 | 8.0 |
| final_original8_segments | RRF_archived_candidates | precision@5 | 0.225 | 1.8 | 8.0 |
| final_original8_segments | RRF_archived_candidates | recall@5 | 1.0 | 8.0 | 8.0 |
| final_original8_segments | RRF_archived_candidates | hit_rate@5 | 1.0 | 8.0 | 8.0 |
| final_original8_segments | RRF_archived_candidates | MRR@5 | 0.875 | 7.0 | 8.0 |
| final_original8_segments | RRF_archived_candidates | MAP@5 | 0.8541666666666666 | 6.833333333333333 | 8.0 |
| final_original8_segments | RRF_archived_candidates | nDCG@5 | 0.8976975370363878 | 7.181580296291102 | 8.0 |
| final_original8_segments | hybrid_score_diagnostic | hit_rate@3 | 1.0 | 8.0 | 8.0 |
| final_original8_segments | hybrid_score_diagnostic | precision@5 | 0.225 | 1.8 | 8.0 |
| final_original8_segments | hybrid_score_diagnostic | recall@5 | 1.0 | 8.0 | 8.0 |
| final_original8_segments | hybrid_score_diagnostic | hit_rate@5 | 1.0 | 8.0 | 8.0 |
| final_original8_segments | hybrid_score_diagnostic | MRR@5 | 0.9375 | 7.5 | 8.0 |
| final_original8_segments | hybrid_score_diagnostic | MAP@5 | 0.9166666666666666 | 7.333333333333333 | 8.0 |
| final_original8_segments | hybrid_score_diagnostic | nDCG@5 | 0.9438313178399557 | 7.550650542719645 | 8.0 |
| final_original8_segments | reranking | hit_rate@3 | 1.0 | 8.0 | 8.0 |
| final_original8_segments | reranking | precision@5 | 0.225 | 1.8 | 8.0 |
| final_original8_segments | reranking | recall@5 | 1.0 | 8.0 | 8.0 |
| final_original8_segments | reranking | hit_rate@5 | 1.0 | 8.0 | 8.0 |
| final_original8_segments | reranking | MRR@5 | 0.9375 | 7.5 | 8.0 |
| final_original8_segments | reranking | MAP@5 | 0.9166666666666666 | 7.333333333333333 | 8.0 |
| final_original8_segments | reranking | nDCG@5 | 0.9438313178399557 | 7.550650542719645 | 8.0 |
| final_original8_segments | selected_context | selected_segment_recall | 1.0 | 9.0 | 9.0 |
| final_original8_segments | selected_context | component_availability | 1.0 | 20.0 | 20.0 |

En el ranking archivado final, FTS5 obtiene Hit@3 2/8, embeddings 8/8, RRF 8/8 y reranking 8/8. MRR@10: 0,3021; 0,8125; 0,8750; 0,9375 respectivamente. El score híbrido retrospectivo y reranking empatan en esta muestra. No es superioridad clínica ni causal.

A–D son configuraciones híbridas con cambios de índice, candidatos y diversidad. En independent22, D maximiza Recall@5/Hit@5 (18/22=81,82%) y nDCG@5 (0,6017), mientras C tiene el mayor MRR@5 (0,5924); no hay ganador universal. E2_lexical histórico significa expansión léxica sobre un híbrido, no FTS5 puro.

En final_original8, FTS5 y embedding se reconstruyen de rangos completos guardados (20 candidatos vectoriales y lista léxica consecutiva). RRF se calcula de esos rangos con k=60 y orden estable vector→léxico. hybrid_score_diagnostic ordena score coseno + 0,10·RRF normalizado: es un diagnóstico retrospectivo del score, no una nueva ejecución ni una ablación causal preregistrada. Reranking usa el orden final congelado. No se infieren latencias separadas para estos componentes. El contexto seleccionado incorpora un límite de tamaño y no se confunde con los tres primeros del ranking.

## Generación por experimento

| dataset | model | metric | value | numerator | denominator | reference_type |
| --- | --- | --- | --- | --- | --- | --- |
| final12_oracle | Haiku4.5_native_JSON | schema_compliance | 1.0 | 12.0 | 12.0 | validación técnica determinista |
| final12_oracle | Haiku4.5_native_JSON | contract_compliance | 0.3333333333333333 | 4.0 | 12.0 | validación técnica determinista |
| final12_oracle | Haiku4.5_native_JSON | response_availability | 1.0 | 12.0 | 12.0 | registro técnico |
| final12_oracle | Haiku4.5_native_JSON | answer_complete_grounded | 0.75 | 6.0 | 8.0 | provisional IA; sin revisión humana de salidas |
| final12_oracle | Haiku4.5_native_JSON | usable_positive_rate | 0.0 | 0.0 | 8.0 | provisional IA; sin revisión humana de salidas |
| final12_retrieved | Haiku4.5_native_JSON | schema_compliance | 1.0 | 12.0 | 12.0 | validación técnica determinista |
| final12_retrieved | Haiku4.5_native_JSON | contract_compliance | 0.5 | 6.0 | 12.0 | validación técnica determinista |
| final12_retrieved | Haiku4.5_native_JSON | response_availability | 1.0 | 12.0 | 12.0 | registro técnico |
| final12_retrieved | Haiku4.5_native_JSON | answer_complete_grounded | 0.7777777777777778 | 7.0 | 9.0 | provisional IA; sin revisión humana de salidas |
| final12_retrieved | Haiku4.5_native_JSON | usable_positive_rate | 0.1111111111111111 | 1.0 | 9.0 | provisional IA; sin revisión humana de salidas |
| micro6_fictional | haiku45_native_json | schema_compliance | 1.0 | 6.0 | 6.0 | determinista; reglas ficticias |
| micro6_fictional | haiku45_native_json | contract_compliance | 1.0 | 6.0 | 6.0 | determinista; reglas ficticias |
| micro6_fictional | haiku45_native_json | response_availability | 1.0 | 6.0 | 6.0 | registro técnico |
| micro6_fictional | haiku45_native_json | positive_complete_grounded | 1.0 | 3.0 | 3.0 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_strict_tool | schema_compliance | 1.0 | 6.0 | 6.0 | determinista; reglas ficticias |
| micro6_fictional | haiku45_strict_tool | contract_compliance | 1.0 | 6.0 | 6.0 | determinista; reglas ficticias |
| micro6_fictional | haiku45_strict_tool | response_availability | 1.0 | 6.0 | 6.0 | registro técnico |
| micro6_fictional | haiku45_strict_tool | positive_complete_grounded | 1.0 | 3.0 | 3.0 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_tool | schema_compliance | 1.0 | 6.0 | 6.0 | determinista; reglas ficticias |
| micro6_fictional | haiku45_tool | contract_compliance | 1.0 | 6.0 | 6.0 | determinista; reglas ficticias |
| micro6_fictional | haiku45_tool | response_availability | 1.0 | 6.0 | 6.0 | registro técnico |
| micro6_fictional | haiku45_tool | positive_complete_grounded | 1.0 | 3.0 | 3.0 | sintética IA; sin validación clínica |
| micro6_fictional | nova2_tool | schema_compliance | 1.0 | 6.0 | 6.0 | determinista; reglas ficticias |
| micro6_fictional | nova2_tool | contract_compliance | 1.0 | 6.0 | 6.0 | determinista; reglas ficticias |
| micro6_fictional | nova2_tool | response_availability | 1.0 | 6.0 | 6.0 | registro técnico |
| micro6_fictional | nova2_tool | positive_complete_grounded | 0.3333333333333333 | 1.0 | 3.0 | sintética IA; sin validación clínica |
| human13_local_generation | Qwen3:1.7B | response_availability | 1.0 | 13.0 | 13.0 | registro técnico local |
| human13_local_generation | Qwen3:1.7B | schema_compliance | 1.0 | 13.0 | 13.0 | determinista; contexto con etiqueta humana |
| human13_local_generation | Qwen3:1.7B | contract_compliance | 0.0 | 0.0 | 13.0 | determinista; contexto con etiqueta humana |
| P2_generation_6 | Nova2_Lite | contract_compliance | 0.8333333333333334 | 5.0 | 6.0 | validación técnica determinista |
| P2_generation_6 | Nova2_Lite | claim_faithfulness | 1.0 | 4.0 | 4.0 | provisional IA; sin revisión humana de salidas |
| P2_generation_6 | Nova2_Lite | unsupported_claim_rate | 0.0 | 0.0 | 4.0 | provisional IA; sin revisión humana de salidas |
| P2_generation_6 | Nova2_Lite | answer_completeness | 0.8 | 4.0 | 5.0 | provisional IA; sin revisión humana de salidas |
| P2_generation_6 | Nova2_Lite | condition_preservation | 0.3333333333333333 | 1.0 | 3.0 | provisional IA; sin revisión humana de salidas |
| P2_generation_neutral_6 | Nova2_Lite | contract_compliance | 0.6666666666666666 | 4.0 | 6.0 | validación técnica determinista |
| P2_generation_neutral_6 | Nova2_Lite | claim_faithfulness | 1.0 | 5.0 | 5.0 | provisional IA; sin revisión humana de salidas |
| P2_generation_neutral_6 | Nova2_Lite | unsupported_claim_rate | 0.0 | 0.0 | 5.0 | provisional IA; sin revisión humana de salidas |
| P2_generation_neutral_6 | Nova2_Lite | answer_completeness | 0.6 | 3.0 | 5.0 | provisional IA; sin revisión humana de salidas |
| P2_generation_neutral_6 | Nova2_Lite | condition_preservation | 0.3333333333333333 | 1.0 | 3.0 | provisional IA; sin revisión humana de salidas |
| multimodel_prompt_partial | haiku45_prompt | response_availability | 1.0 | 1.0 | 1.0 | registro técnico |
| multimodel_prompt_partial | haiku45_prompt | schema_compliance | 0.0 | 0.0 | 1.0 | validación estricta original |
| multimodel_prompt_partial | nova2_prompt | response_availability | 1.0 | 16.0 | 16.0 | registro técnico |
| multimodel_prompt_partial | nova2_prompt | schema_compliance | 0.0 | 0.0 | 16.0 | validación estricta original |
| constrained_ids1_of6 | Haiku4.5_native_JSON | response_availability | 1.0 | 1.0 | 1.0 | validación técnica |
| constrained_ids1_of6 | Haiku4.5_native_JSON | schema_compliance | 1.0 | 1.0 | 1.0 | validación técnica |
| constrained_ids1_of6 | Haiku4.5_native_JSON | contract_compliance | 0.0 | 0.0 | 1.0 | validación técnica |
| synthetic_pilot12 | Nova2_Lite | response_availability | 0.9166666666666666 | 11.0 | 12.0 | sintética IA; sin validación clínica |
| synthetic_pilot12 | Nova2_Lite | contract_compliance | 1.0 | 11.0 | 11.0 | sintética IA; sin validación clínica |

Qwen3:1.7B produce 13/13 esquemas crudos válidos, 3/13 alineaciones de citas y 0/13 contratos completos, absteniéndose 13/13 pese a 10 contextos positivos humanos. Las abstenciones con claims violan el contrato. No hubo revisión humana de la semántica de esas salidas.

El benchmark antiguo por prompt produjo 0/17 JSON originales válidos entre respuestas, con un fallo de proveedor adicional; no se retiran fences para rescatar las métricas. El microbenchmark es otro dataset/mecanismo: los cuatro brazos obtienen 6/6 estructura y contrato. Inspección IA: Nova Tool 1/3 positivos completos; Haiku nativo, Tool y Strict Tool 3/3. Strict Tool responde con otra fuente en M05 y solo acierta 2/3 abstenciones; las demás modalidades 3/3. Se conserva la diferencia entre el proxy léxico congelado (Haiku nativo 2/3) y el juicio semántico IA (3/3), sin reescribir regex o salidas.

IDs restringidos: 1/6 ejecutado, 5 sin ejecutar por STOP. JSON/esquema 1/1; contrato resuelto 0/1 por repetir E002 entre dos claims. Dos selecciones son existentes y pertinentes; cero IDs necesarios omitidos o extras irrelevantes. Semántica IA: 1/2 claims plenamente respaldado y 1/2 parcial por fortalecer modalidad. No se clasifica el parcial como alucinación completa ni se atribuye literalidad backend al modelo. Dos negativos previstos sin evaluar: abstención NA.

## Abstenciones

| dataset | model | category | count | denominator | reference_type |
| --- | --- | --- | --- | --- | --- |
| final12_oracle | Haiku4.5_native_JSON | respondible_correcta_segun_criterio | 6 | 12 | provisional IA; sin revisión humana de salidas |
| final12_oracle | Haiku4.5_native_JSON | respondible_incorrecta_segun_criterio | 2 | 12 | provisional IA; sin revisión humana de salidas |
| final12_oracle | Haiku4.5_native_JSON | respondible_respuesta_sin_juicio | 0 | 12 | provisional IA; sin revisión humana de salidas |
| final12_oracle | Haiku4.5_native_JSON | respondible_abstencion_innecesaria | 0 | 12 | provisional IA; sin revisión humana de salidas |
| final12_oracle | Haiku4.5_native_JSON | no_respondible_bloqueada | 4 | 12 | provisional IA; sin revisión humana de salidas |
| final12_oracle | Haiku4.5_native_JSON | no_respondible_contestada | 0 | 12 | provisional IA; sin revisión humana de salidas |
| final12_retrieved | Haiku4.5_native_JSON | respondible_correcta_segun_criterio | 7 | 12 | provisional IA; sin revisión humana de salidas |
| final12_retrieved | Haiku4.5_native_JSON | respondible_incorrecta_segun_criterio | 1 | 12 | provisional IA; sin revisión humana de salidas |
| final12_retrieved | Haiku4.5_native_JSON | respondible_respuesta_sin_juicio | 0 | 12 | provisional IA; sin revisión humana de salidas |
| final12_retrieved | Haiku4.5_native_JSON | respondible_abstencion_innecesaria | 1 | 12 | provisional IA; sin revisión humana de salidas |
| final12_retrieved | Haiku4.5_native_JSON | no_respondible_bloqueada | 3 | 12 | provisional IA; sin revisión humana de salidas |
| final12_retrieved | Haiku4.5_native_JSON | no_respondible_contestada | 0 | 12 | provisional IA; sin revisión humana de salidas |
| micro6_fictional | haiku45_native_json | respondible_correcta_segun_criterio | 3 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_native_json | respondible_incorrecta_segun_criterio | 0 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_native_json | respondible_respuesta_sin_juicio | 0 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_native_json | respondible_abstencion_innecesaria | 0 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_native_json | no_respondible_bloqueada | 3 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_native_json | no_respondible_contestada | 0 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_strict_tool | respondible_correcta_segun_criterio | 3 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_strict_tool | respondible_incorrecta_segun_criterio | 0 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_strict_tool | respondible_respuesta_sin_juicio | 0 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_strict_tool | respondible_abstencion_innecesaria | 0 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_strict_tool | no_respondible_bloqueada | 2 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_strict_tool | no_respondible_contestada | 1 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_tool | respondible_correcta_segun_criterio | 3 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_tool | respondible_incorrecta_segun_criterio | 0 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_tool | respondible_respuesta_sin_juicio | 0 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_tool | respondible_abstencion_innecesaria | 0 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_tool | no_respondible_bloqueada | 3 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | haiku45_tool | no_respondible_contestada | 0 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | nova2_tool | respondible_correcta_segun_criterio | 1 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | nova2_tool | respondible_incorrecta_segun_criterio | 2 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | nova2_tool | respondible_respuesta_sin_juicio | 0 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | nova2_tool | respondible_abstencion_innecesaria | 0 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | nova2_tool | no_respondible_bloqueada | 3 | 6 | sintética IA; sin validación clínica |
| micro6_fictional | nova2_tool | no_respondible_contestada | 0 | 6 | sintética IA; sin validación clínica |
| human13_local_generation | Qwen3:1.7B | respondible_correcta_segun_criterio | 0 | 13 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_local_generation | Qwen3:1.7B | respondible_incorrecta_segun_criterio | 0 | 13 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_local_generation | Qwen3:1.7B | respondible_respuesta_sin_juicio | 0 | 13 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_local_generation | Qwen3:1.7B | respondible_abstencion_innecesaria | 10 | 13 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_local_generation | Qwen3:1.7B | no_respondible_bloqueada | 3 | 13 | humana, primer pase de suficiencia; salidas no revisadas |
| human13_local_generation | Qwen3:1.7B | no_respondible_contestada | 0 | 13 | humana, primer pase de suficiencia; salidas no revisadas |

Oracle: estado de abstención correcto 4/4; estado y motivo íntegro 3/4. Retrieved: 3/3 y 3/3. No hay respuestas a contextos negativos en el experimento final; sí una abstención innecesaria entre 9 positivos Retrieved. Las respuestas respondibles correctas de esta distribución significan contenido completo/fundamentado, sin exigir contrato; utilidad con contrato se presenta aparte.

## Citas y afirmaciones no fundamentadas

| dataset | model | metric | value | numerator | denominator | unit | reference_type |
| --- | --- | --- | --- | --- | --- | --- | --- |
| final12_oracle | Haiku4.5_native_JSON | citation_resolvable_rate | 0.0 | 0.0 | 19.0 | cita en respuesta emitida | validación técnica determinista |
| final12_oracle | Haiku4.5_native_JSON | citation_exact_resolvable_rate | 0.0 | 0.0 | 19.0 | cita en respuesta emitida | validación técnica determinista |
| final12_oracle | Haiku4.5_native_JSON | quote_occurs_anywhere_diagnostic | 0.7894736842105263 | 15.0 | 19.0 | cita en respuesta emitida | validación técnica determinista |
| final12_oracle | Haiku4.5_native_JSON | claims_with_citation | 1.0 | 19.0 | 19.0 | afirmación | validación técnica determinista |
| final12_oracle | Haiku4.5_native_JSON | claims_with_exact_resolvable_citation | 0.0 | 0.0 | 19.0 | afirmación | validación técnica determinista |
| final12_retrieved | Haiku4.5_native_JSON | citation_resolvable_rate | 0.52 | 13.0 | 25.0 | cita en respuesta emitida | validación técnica determinista |
| final12_retrieved | Haiku4.5_native_JSON | citation_exact_resolvable_rate | 0.48 | 12.0 | 25.0 | cita en respuesta emitida | validación técnica determinista |
| final12_retrieved | Haiku4.5_native_JSON | quote_occurs_anywhere_diagnostic | 0.8 | 20.0 | 25.0 | cita en respuesta emitida | validación técnica determinista |
| final12_retrieved | Haiku4.5_native_JSON | claims_with_citation | 1.0 | 21.0 | 21.0 | afirmación | validación técnica determinista |
| final12_retrieved | Haiku4.5_native_JSON | claims_with_exact_resolvable_citation | 0.42857142857142855 | 9.0 | 21.0 | afirmación | validación técnica determinista |
| P2_generation_6 | Nova2_Lite | unsupported_claim_rate | 0.0 | 0.0 | 4.0 | afirmación | provisional IA; sin revisión humana de salidas |
| P2_generation_6 | Nova2_Lite | contradiction_rate | 0.0 | 0.0 | 4.0 | afirmación | provisional IA; sin revisión humana de salidas |
| P2_generation_6 | Nova2_Lite | citation_semantic_precision | 1.0 | 4.0 | 4.0 | cita | provisional IA; sin revisión humana de salidas |
| P2_generation_6 | Nova2_Lite | citation_semantic_recall_emitted_claims | 1.0 | 4.0 | 4.0 | afirmación | provisional IA; sin revisión humana de salidas |
| P2_generation_neutral_6 | Nova2_Lite | unsupported_claim_rate | 0.0 | 0.0 | 5.0 | afirmación | provisional IA; sin revisión humana de salidas |
| P2_generation_neutral_6 | Nova2_Lite | contradiction_rate | 0.0 | 0.0 | 5.0 | afirmación | provisional IA; sin revisión humana de salidas |
| P2_generation_neutral_6 | Nova2_Lite | citation_semantic_precision | 1.0 | 5.0 | 5.0 | cita | provisional IA; sin revisión humana de salidas |
| P2_generation_neutral_6 | Nova2_Lite | citation_semantic_recall_emitted_claims | 1.0 | 5.0 | 5.0 | afirmación | provisional IA; sin revisión humana de salidas |
| constrained_ids1_of6 | Haiku4.5_native_JSON | fully_supported_claim_rate | 0.5 | 1.0 | 2.0 | caso | provisional IA; sin revisión humana de salidas |
| constrained_ids1_of6 | Haiku4.5_native_JSON | partially_supported_claim_rate | 0.5 | 1.0 | 2.0 | caso | provisional IA; sin revisión humana de salidas |

En final, 0/19 citas Oracle y 12/25 Retrieved son exactas y resolubles; total 12/44. Hay 35/44 textos literales presentes en algún contexto como diagnóstico separado, sin reparar refs. La tasa general de afirmaciones no fundamentadas es NA. P2 observa 0/4 no respaldadas por variante, con juicio IA y cobertura reducida; el caso IDs tiene una afirmación parcial entre dos. No se suman esas poblaciones incompatibles.

## Oracle, etapas y atribución

En ocho positivos originales hay evidencia y 20/20 componentes presentes. La comprensión de consultas no se aisló experimentalmente en este tramo: NA como etapa causal. Ranking y contexto tienen respaldo archivado; no son prueba de relevancia exhaustiva. La generación mantiene esquema 8/8 y contenido completo 6/8 por condición. El contrato de citas reduce a 0/8 Oracle y 1/8 Retrieved en ese mismo subconjunto; en el total respondible Retrieved es 1/9. Las dimensiones no forman un embudo monotónico: esquema puede ser válido aunque el contenido esté incompleto. El diagrama conserva N=8 y declara esta limitación.

Éxito E2E documental, contando además abstenciones con motivo íntegro y contrato: Oracle 3/12 y Retrieved 4/12; esta métrica no convierte abstenciones en respuestas positivas útiles.

La regla de E02 exige más detalles que la formulación literal de la pregunta; el contador congelado no se suaviza, pero se reconoce esta ambigüedad. E08 Oracle omite un matiz/negación; E07 Retrieved se abstiene pese a tener evidencia. No se atribuye al modelo la elección de contratos o de referencias; el rechazo de IDs depende de una regla global congelada del diseño.

## Comparaciones emparejadas y estadística

| dataset | model_a | model_b | n | a_only | b_only | difference_b_minus_a | mcnemar_exact_p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| final/official_contract_valid | oracle | retrieved | 12 | 1 | 3 | 0.16666666666666666 | 0.625 |
| final/positive_complete_grounded_content_local | oracle | retrieved | 8 | 1 | 1 | 0.0 | 1.0 |
| final/usable_documental_answer_under_frozen_criteria | oracle | retrieved | 8 | 0 | 1 | 0.125 | 1.0 |
| query_new24 | baseline | NLI | 24 | 12 | 1 | -0.4583333333333333 | 0.00341796875 |
| query_new24 | baseline | Qwen | 24 | 4 | 3 | -0.041666666666666664 | 1.0 |
| query_new24 | baseline | Nova2 | 24 | 0 | 7 | 0.2916666666666667 | 0.015625 |
| query_new24 | baseline | merge | 24 | 0 | 3 | 0.125 | 0.25 |
| query_new24 | NLI | Qwen | 24 | 0 | 10 | 0.4166666666666667 | 0.001953125 |
| query_new24 | NLI | Nova2 | 24 | 0 | 18 | 0.75 | 7.62939453125e-06 |
| query_new24 | NLI | merge | 24 | 0 | 14 | 0.5833333333333334 | 0.0001220703125 |
| query_new24 | Qwen | Nova2 | 24 | 0 | 8 | 0.3333333333333333 | 0.0078125 |
| query_new24 | Qwen | merge | 24 | 0 | 4 | 0.16666666666666666 | 0.125 |
| query_new24 | Nova2 | merge | 24 | 4 | 0 | -0.16666666666666666 | 0.125 |
| micro6_content_or_abstention | haiku45_tool | nova2_tool | 6 | 2 | 0 | -0.3333333333333333 | 0.5 |
| micro6_content_or_abstention | haiku45_tool | haiku45_strict_tool | 6 | 1 | 0 | -0.16666666666666666 | 1.0 |
| micro6_content_or_abstention | haiku45_tool | haiku45_native_json | 6 | 0 | 0 | 0.0 | 1.0 |
| micro6_content_or_abstention | nova2_tool | haiku45_strict_tool | 6 | 1 | 2 | 0.16666666666666666 | 1.0 |
| micro6_content_or_abstention | nova2_tool | haiku45_native_json | 6 | 0 | 2 | 0.3333333333333333 | 0.5 |
| micro6_content_or_abstention | haiku45_strict_tool | haiku45_native_json | 6 | 0 | 1 | 0.16666666666666666 | 1.0 |
| independent22_hit@5 | A | B | 22 | 1 | 0 | -0.045454545454545456 | 1.0 |
| independent22_hit@5 | A | C | 22 | 1 | 1 | 0.0 | 1.0 |
| independent22_hit@5 | A | D | 22 | 1 | 2 | 0.045454545454545456 | 1.0 |
| independent22_hit@5 | B | C | 22 | 0 | 1 | 0.045454545454545456 | 1.0 |
| independent22_hit@5 | B | D | 22 | 0 | 2 | 0.09090909090909091 | 0.5 |
| independent22_hit@5 | C | D | 22 | 1 | 2 | 0.045454545454545456 | 1.0 |

Comparaciones válidas: estados/contratos Oracle–Retrieved en 12 preguntas compartidas, contenido y utilidad en los ocho positivos originales; cuatro brazos en las mismas seis reglas; A–D en las mismas 22 consultas; query understanding en las mismas 24. E12 cambia de referencia por contexto, por lo que la exactitud de estado mide adecuación a contextos distintos. Query understanding usa una salida multietiqueta: se calculan macro/micro/weighted por tema y se conserva la membresía histórica (16/24 baseline, 5/24 NLI, 15/24 Qwen, 19/24 merge, 23/24 Nova). La coincidencia exacta de todos los temas es otra métrica; no se elimina un tema extra para elevar el resultado. NLI sintético permite curvas ROC y PR porque conserva scores continuos, sin interpretarlos como probabilidades calibradas.

No hay comparación clínica válida Qwen–Nova–Haiku sobre datasets diferentes.

McNemar exacto usa solo pares discordantes; no se realizan inferencias fuertes, ni se afirma equivalencia por p grande. Hay multiplicidad no ajustada. Los 24 outputs finales proceden de 12 preguntas, los 24 del micro de seis reglas repetidas. El experimento final proviene de un único documento; benchmark independiente comparte documentos y páginas; challenge tiene 150 pares en cinco documentos y 91 páginas. La independencia por secciones/semántica no está demostrada. No hay base para un IC poblacional clínico o para bootstrap por documento con un solo documento final.

## Rendimiento y costes

| dataset | model | scope | n | mean | median | std | p90 | p95 | p99 | min | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| challenge150_suficiencia | C_local_judge | juicio local Qwen; concurrencia histórica | 150 | 2.2291797895062095 | 1.8843704585015075 | 1.3288316685102046 | 3.0660112910118187 | 4.3895460839994485 | 8.903465583993238 | 0.916947457997594 | 10.560119791000034 |
| P0_24 | Nova2 | inferencia remota archivada | 24 | 1.1378159479997219 | 1.0194444795051822 | 0.2675927736497339 | 1.6886410840088502 | 1.7321695830032695 | NA | 0.8055379589932272 | 1.7419185420003487 |
| independent22_pages | A | recuperación local histórica completa, incluye clasificación | 22 | 0.15580951881962724 | 0.15240983349940507 | 0.041239751393116475 | 0.21551033300056588 | 0.2158917500055395 | NA | 0.0888840830011759 | 0.2508608749922132 |
| independent22_pages | B | recuperación local histórica completa, incluye clasificación | 22 | 0.16823510222721696 | 0.15761775000282796 | 0.04068156089573059 | 0.2320534580067033 | 0.23272137499589007 | NA | 0.09511770801327657 | 0.23925808399508242 |
| independent22_pages | C | recuperación local histórica completa, incluye clasificación | 22 | 0.16493724050153766 | 0.15491837499575922 | 0.03846749436400384 | 0.2299551670002984 | 0.23316850000992417 | NA | 0.0915814159961883 | 0.23599712499708403 |
| independent22_pages | D | recuperación local histórica completa, incluye clasificación | 22 | 0.16497041859177194 | 0.15790447900508298 | 0.03505515901294692 | 0.22160233301110566 | 0.22488208299910184 | NA | 0.0932237079978222 | 0.22709441700135358 |
| final12_contexts | hybrid_rerank | recuperación local congelada; independiente del tiempo de inferencia remota | 12 | 0.37902530916714267 | 0.1969698954926571 | 0.4199174792146712 | 0.7121311670052819 | 1.5929811249952763 | NA | 0.15250491700135171 | 1.5929811249952763 |
| legacy7_experimentos_retrieval | E0_baseline | recuperación local histórica | 7 | 0.13877619685289183 | 0.1086274169938406 | 0.09088531169336433 | 0.33537049998994917 | 0.33537049998994917 | NA | 0.07473383400065359 | 0.33537049998994917 |
| legacy7_experimentos_retrieval | E1_dentition | recuperación local histórica | 7 | 0.11320727371327978 | 0.11796991700248327 | 0.033729318070826395 | 0.17877933400450274 | 0.17877933400450274 | NA | 0.08320083298895042 | 0.17877933400450274 |
| legacy7_experimentos_retrieval | E2_lexical | recuperación local histórica | 7 | 0.1070512142822346 | 0.11375154099368956 | 0.03115448737896755 | 0.16394508299708832 | 0.16394508299708832 | NA | 0.07604804199945647 | 0.16394508299708832 |
| legacy7_experimentos_retrieval | E3_combined | recuperación local histórica | 7 | 0.11691761314120543 | 0.1211745839973446 | 0.032324956720456675 | 0.1784486660035327 | 0.1784486660035327 | NA | 0.084176958000171 | 0.1784486660035327 |
| legacy7_experimentos_diversidad | D0_baseline | recuperación local histórica | 7 | 0.11978735128858327 | 0.1131518330075778 | 0.03916047858620294 | 0.17711175000295043 | 0.17711175000295043 | NA | 0.07649900000251364 | 0.17711175000295043 |
| legacy7_experimentos_diversidad | D1_diversity_1 | recuperación local histórica | 7 | 0.1065783155707842 | 0.1126104589930037 | 0.03106040889274535 | 0.16425512499699835 | 0.16425512499699835 | NA | 0.07632337500399444 | 0.16425512499699835 |
| legacy7_experimentos_diversidad | D2_diversity_2 | recuperación local histórica | 7 | 0.10646707128658559 | 0.11158970800170209 | 0.0297218224153384 | 0.16277862500282936 | 0.16277862500282936 | NA | 0.07541195800877176 | 0.16277862500282936 |
| legacy7_experimentos_diversidad | D3_candidates_40 | recuperación local histórica | 7 | 0.11687730971191611 | 0.12180700000317302 | 0.03450023537200052 | 0.18475945899263024 | 0.18475945899263024 | NA | 0.08714608399895951 | 0.18475945899263024 |
| legacy7_experimentos_diversidad | D4_candidates_40_diversity_1 | recuperación local histórica | 7 | 0.117200767714946 | 0.12163241600501351 | 0.03356672689391222 | 0.18197229100042023 | 0.18197229100042023 | NA | 0.08659491699654609 | 0.18197229100042023 |
| legacy7_experimentos_diversidad | D5_candidates_40_diversity_2 | recuperación local histórica | 7 | 0.11701332143067182 | 0.12180287500086706 | 0.03459228202549441 | 0.1851025420037331 | 0.1851025420037331 | NA | 0.08720312500372529 | 0.1851025420037331 |
| legacy7_index_versions | V1 | recuperación local histórica | 7 | 0.11023180343077651 | 0.11621162500523496 | 0.03590150127189001 | 0.1793836669967277 | 0.1793836669967277 | NA | 0.07865900000615511 | 0.1793836669967277 |
| legacy7_index_versions | V2 | recuperación local histórica | 7 | 0.10753899985866155 | 0.11142758300411515 | 0.03386331306179013 | 0.17436925000220072 | 0.17436925000220072 | NA | 0.07634475000668317 | 0.17436925000220072 |
| independent22_baseline_snapshot | A | recuperación local histórica | 22 | 0.1463666078178159 | 0.1437803744993289 | 0.03695227721488375 | 0.20385333300509956 | 0.20520829199813306 | NA | 0.08278070799133275 | 0.21220870901015587 |
| independent22_baseline_snapshot | B | recuperación local histórica | 22 | 0.15790348481691166 | 0.15017914550116984 | 0.04120916978908962 | 0.22277654199569952 | 0.22648512499290518 | NA | 0.0918827920104377 | 0.22984908400394488 |
| independent22_baseline_snapshot | C | recuperación local histórica | 22 | 0.15597321599952094 | 0.15620741650491254 | 0.037680872723192926 | 0.21744358399882913 | 0.2259858329925919 | NA | 0.09095562499715015 | 0.22662370900798123 |
| independent22_baseline_snapshot | D | recuperación local histórica | 22 | 0.15522564577391182 | 0.15188987499277573 | 0.0387918351008017 | 0.21255358299822547 | 0.22187304199906066 | NA | 0.09002575000340585 | 0.2276895419927314 |
| final12_oracle | Haiku4.5_native_JSON | inferencia remota cliente; no latencia completa de consulta | 12 | 2.872021277915337 | 2.8920793125143973 | 0.7199272916683774 | 3.8704184160160366 | 3.880621207994409 | NA | 1.8446262090001255 | 3.880621207994409 |
| final12_retrieved | Haiku4.5_native_JSON | inferencia remota cliente; no latencia completa de consulta | 12 | 3.048608784668128 | 3.2314821040054085 | 0.6063758390126226 | 3.589045458997134 | 3.9464305829897057 | NA | 2.223631958011538 | 3.9464305829897057 |
| micro6_fictional | haiku45_native_json | inferencia remota cliente; N=6 | 6 | 2.004895576494164 | 1.553939999997965 | 1.0977903849553199 | 4.238091332983458 | 4.238091332983458 | NA | 1.474034417013172 | 4.238091332983458 |
| micro6_fictional | haiku45_strict_tool | inferencia remota cliente; N=6 | 6 | 2.2381323401641566 | 1.7656992085103411 | 1.1955553898400646 | 4.655425207980443 | 4.655425207980443 | NA | 1.5186420409881976 | 4.655425207980443 |
| micro6_fictional | haiku45_tool | inferencia remota cliente; N=6 | 6 | 1.6136662221688312 | 1.5943947920022765 | 0.16519186363121235 | 1.9201630000025034 | 1.9201630000025034 | NA | 1.4462096659990493 | 1.9201630000025034 |
| micro6_fictional | nova2_tool | inferencia remota cliente; N=6 | 6 | 1.3735857291709788 | 1.2294403124978999 | 0.3724221678784059 | 2.0130932080210187 | 2.0130932080210187 | NA | 1.0258924170047976 | 2.0130932080210187 |
| human13_local_generation | Qwen3:1.7B | inferencia local completa Ollama | 13 | 15.06646751615559 | 13.765049500012537 | 5.595074079051521 | 22.195924833999015 | 22.803500583017012 | NA | 7.430002750013955 | 22.803500583017012 |
| P2_generation_6 | Nova2_Lite | inferencia remota archivada | 6 | 1.7776188818340113 | 1.5546915415034164 | 0.6491503326110918 | 3.052482333005173 | 3.052482333005173 | NA | 1.2918096670036903 | 3.052482333005173 |
| P2_generation_neutral_6 | Nova2_Lite | inferencia remota archivada | 6 | 2.608921854334767 | 2.5274699379951926 | 0.41992094122669915 | 3.366510375009966 | 3.366510375009966 | NA | 2.179392874997575 | 3.366510375009966 |
| P3_claims_relations | Nova2_Lite | juicio remoto de relaciones archivado | 20 | 1.288451751950197 | 1.2077329370004009 | 0.32777581742748896 | 1.694699750005384 | 1.9337117919931188 | NA | 0.9359015410009306 | 2.073756375000812 |
| P3_claims_documental_relations | Nova2_Lite | juicio remoto de relaciones archivado | 12 | 1.502920111084677 | 1.3155278750055004 | 0.6251254641325957 | 1.818583000000217 | 3.227327915999922 | NA | 0.9520020839991048 | 3.227327915999922 |
| multimodel_prompt_partial | haiku45_prompt | inferencia remota completada; fallos excluidos de distribución de latencia | 1 | 1.5065705419983715 | 1.5065705419983715 | NA | NA | NA | NA | 1.5065705419983715 | 1.5065705419983715 |
| multimodel_prompt_partial | nova2_prompt | inferencia remota completada; fallos excluidos de distribución de latencia | 16 | 1.3074884193119942 | 1.281520124990493 | 0.1710046742699387 | 1.5189312500006054 | 1.6778801670006942 | NA | 1.0637684169923887 | 1.6778801670006942 |
| constrained_ids1_of6 | Haiku4.5_native_JSON | inferencia remota única; sin percentiles | 1 | 3.8946188330010045 | 3.8946188330010045 | NA | NA | NA | NA | 3.8946188330010045 | 3.8946188330010045 |
| synthetic_pilot12 | Nova2_Lite | inferencia remota entre respuestas recibidas | 11 | 1.4066471401800464 | 1.329790417003096 | 0.3780535229393214 | 1.435373416999937 | 2.47812712501036 | NA | 1.0391476249933476 | 2.47812712501036 |
| query70 | Nova2_Lite | extracción de consulta remota archivada; 24 nuevos y 46 históricos | 70 | 1.3273983946845485 | 1.2872134164936142 | 0.18921938135582936 | 1.485416957992129 | 1.7681264169950737 | NA | 1.125366790991393 | 2.080780499993125 |

| dataset | model | metric | value | numerator | denominator | missing |
| --- | --- | --- | --- | --- | --- | --- |
| final12_oracle | Haiku4.5_native_JSON | input_tokens | 17134.0 | 17134.0 | 1.0 | 0 |
| final12_oracle | Haiku4.5_native_JSON | output_tokens | 3524.0 | 3524.0 | 1.0 | 0 |
| final12_oracle | Haiku4.5_native_JSON | cost_total_reported_usd | 0.038229400000000004 | 0.038229400000000004 | 1.0 | 0 |
| final12_oracle | Haiku4.5_native_JSON | cost_mean_known_request_usd | 0.0031857833333333338 | 0.038229400000000004 | 12.0 | 0 |
| final12_oracle | Haiku4.5_native_JSON | cost_per_usable_answer_usd | NA | 0.038229400000000004 | 0.0 | 0 |
| final12_retrieved | Haiku4.5_native_JSON | input_tokens | 29487.0 | 29487.0 | 1.0 | 0 |
| final12_retrieved | Haiku4.5_native_JSON | output_tokens | 3671.0 | 3671.0 | 1.0 | 0 |
| final12_retrieved | Haiku4.5_native_JSON | cost_total_reported_usd | 0.0526262 | 0.0526262 | 1.0 | 0 |
| final12_retrieved | Haiku4.5_native_JSON | cost_mean_known_request_usd | 0.004385516666666666 | 0.0526262 | 12.0 | 0 |
| final12_retrieved | Haiku4.5_native_JSON | cost_per_usable_answer_usd | 0.0526262 | 0.0526262 | 1.0 | 0 |
| micro6_fictional | haiku45_native_json | input_tokens | 5688.0 | 5688.0 | 1.0 | 0 |
| micro6_fictional | haiku45_native_json | output_tokens | 535.0 | 535.0 | 1.0 | 0 |
| micro6_fictional | haiku45_native_json | cost_total_reported_usd | 0.0091993 | 0.0091993 | 1.0 | 0 |
| micro6_fictional | haiku45_native_json | cost_mean_known_request_usd | 0.0015332166666666668 | 0.0091993 | 6.0 | 0 |
| micro6_fictional | haiku45_native_json | cost_per_usable_answer_usd | 0.0030664333333333335 | 0.0091993 | 3.0 | 0 |
| micro6_fictional | haiku45_strict_tool | input_tokens | 7584.0 | 7584.0 | 1.0 | 0 |
| micro6_fictional | haiku45_strict_tool | output_tokens | 909.0 | 909.0 | 1.0 | 0 |
| micro6_fictional | haiku45_strict_tool | cost_total_reported_usd | 0.0133419 | 0.0133419 | 1.0 | 0 |
| micro6_fictional | haiku45_strict_tool | cost_mean_known_request_usd | 0.00222365 | 0.0133419 | 6.0 | 0 |
| micro6_fictional | haiku45_strict_tool | cost_per_usable_answer_usd | 0.0044473 | 0.0133419 | 3.0 | 0 |
| micro6_fictional | haiku45_tool | input_tokens | 7584.0 | 7584.0 | 1.0 | 0 |
| micro6_fictional | haiku45_tool | output_tokens | 966.0 | 966.0 | 1.0 | 0 |
| micro6_fictional | haiku45_tool | cost_total_reported_usd | 0.013655400000000002 | 0.013655400000000002 | 1.0 | 0 |
| micro6_fictional | haiku45_tool | cost_mean_known_request_usd | 0.0022759000000000004 | 0.013655400000000002 | 6.0 | 0 |
| micro6_fictional | haiku45_tool | cost_per_usable_answer_usd | 0.004551800000000001 | 0.013655400000000002 | 3.0 | 0 |
| micro6_fictional | nova2_tool | input_tokens | 8430.0 | 8430.0 | 1.0 | 0 |
| micro6_fictional | nova2_tool | output_tokens | 779.0 | 779.0 | 1.0 | 0 |
| micro6_fictional | nova2_tool | cost_total_reported_usd | 0.005612123 | 0.005612123 | 1.0 | 0 |
| micro6_fictional | nova2_tool | cost_mean_known_request_usd | 0.0009353538333333333 | 0.005612123 | 6.0 | 0 |
| micro6_fictional | nova2_tool | cost_per_usable_answer_usd | 0.005612123 | 0.005612123 | 1.0 | 0 |
| human13_local_generation | Qwen3:1.7B | input_tokens | 10446.0 | 10446.0 | 1.0 | 0 |
| human13_local_generation | Qwen3:1.7B | output_tokens | 5659.0 | 5659.0 | 1.0 | 0 |
| multimodel_prompt_partial | haiku45_prompt | input_tokens | 854.0 | 854.0 | 1.0 | 0 |
| multimodel_prompt_partial | haiku45_prompt | output_tokens | 145.0 | 145.0 | 1.0 | 0 |
| multimodel_prompt_partial | haiku45_prompt | cost_total_reported_usd | 0.0017369 | 0.0017369 | 1.0 | 0 |
| multimodel_prompt_partial | haiku45_prompt | cost_mean_known_request_usd | 0.0017369 | 0.0017369 | 1.0 | 0 |
| multimodel_prompt_partial | nova2_prompt | input_tokens | 12802.0 | 12802.0 | 1.0 | 0 |
| multimodel_prompt_partial | nova2_prompt | output_tokens | 2071.0 | 2071.0 | 1.0 | 0 |
| multimodel_prompt_partial | nova2_prompt | cost_total_reported_usd | 0.011326095 | 0.011326095 | 1.0 | 0 |
| multimodel_prompt_partial | nova2_prompt | cost_mean_known_request_usd | 0.0007078809375 | 0.011326095 | 16.0 | 0 |
| constrained_ids1_of6 | Haiku4.5_native_JSON | input_tokens | 1251.0 | 1251.0 | 1.0 | 0 |
| constrained_ids1_of6 | Haiku4.5_native_JSON | output_tokens | 189.0 | 189.0 | 1.0 | 0 |
| constrained_ids1_of6 | Haiku4.5_native_JSON | cost_total_reported_usd | 0.0024156000000000004 | 0.0024156000000000004 | 1.0 | 0 |
| constrained_ids1_of6 | Haiku4.5_native_JSON | cost_mean_known_request_usd | 0.0024156000000000004 | 0.0024156000000000004 | 1.0 | 0 |
| constrained_ids1_of6 | Haiku4.5_native_JSON | cost_per_usable_answer_usd | NA | 0.0024156000000000004 | 0.0 | 0 |
| P0_sufficiency_phase | Nova2_Lite | cost_total_reported_usd | 0.013244473 | 0.013244473 | 1.0 | 0 |
| P0_sufficiency_phase | Nova2_Lite | input_tokens | 30036.0 | 30036.0 | 1.0 | 0 |
| P0_sufficiency_phase | Nova2_Lite | output_tokens | 637.0 | 637.0 | 1.0 | 0 |
| P0_sufficiency_phase | Nova2_Lite | cost_mean_known_request_usd | 0.0005518530416666667 | 0.013244473 | 24.0 | 0 |
| P1_query_phase | Nova2_Lite | cost_total_reported_usd | 0.06599211299999999 | 0.06599211299999999 | 1.0 | 0 |
| P1_query_phase | Nova2_Lite | input_tokens | 100251.0 | 100251.0 | 1.0 | 0 |
| P1_query_phase | Nova2_Lite | output_tokens | 9027.0 | 9027.0 | 1.0 | 0 |
| P1_query_phase | Nova2_Lite | cost_mean_known_request_usd | 0.0009427444714285713 | 0.06599211299999999 | 70.0 | 0 |
| P2_generation_phase | Nova2_Lite | cost_total_reported_usd | 0.00687577 | 0.00687577 | 1.0 | 0 |
| P2_generation_phase | Nova2_Lite | input_tokens | 10551.0 | 10551.0 | 1.0 | 0 |
| P2_generation_phase | Nova2_Lite | output_tokens | 928.0 | 928.0 | 1.0 | 0 |
| P2_generation_phase | Nova2_Lite | cost_mean_known_request_usd | 0.0011459616666666666 | 0.00687577 | 6.0 | 0 |
| P2_generation_neutral_phase | Nova2_Lite | cost_total_reported_usd | 0.007271957 | 0.007271957 | 1.0 | 0 |
| P2_generation_neutral_phase | Nova2_Lite | input_tokens | 10437.0 | 10437.0 | 1.0 | 0 |
| P2_generation_neutral_phase | Nova2_Lite | output_tokens | 1067.0 | 1067.0 | 1.0 | 0 |
| P2_generation_neutral_phase | Nova2_Lite | cost_mean_known_request_usd | 0.0012119928333333334 | 0.007271957 | 6.0 | 0 |
| P3_claims_phase | Nova2_Lite | cost_total_reported_usd | 0.009134356 | 0.009134356 | 1.0 | 0 |
| P3_claims_phase | Nova2_Lite | input_tokens | 19747.0 | 19747.0 | 1.0 | 0 |
| P3_claims_phase | Nova2_Lite | output_tokens | 554.0 | 554.0 | 1.0 | 0 |
| P3_claims_phase | Nova2_Lite | cost_mean_known_request_usd | 0.0004567178 | 0.009134356 | 20.0 | 0 |
| P3_claims_documental_phase | Nova2_Lite | cost_total_reported_usd | 0.005784042 | 0.005784042 | 1.0 | 0 |
| P3_claims_documental_phase | Nova2_Lite | input_tokens | 12646.0 | 12646.0 | 1.0 | 0 |
| P3_claims_documental_phase | Nova2_Lite | output_tokens | 334.0 | 334.0 | 1.0 | 0 |
| P3_claims_documental_phase | Nova2_Lite | cost_mean_known_request_usd | 0.00048200349999999995 | 0.005784042 | 12.0 | 0 |
| global_frozen_ledger | all_historical | input_tokens | 345867.0 | 345867.0 | 1.0 | 0 |
| global_frozen_ledger | all_historical | output_tokens | 33470.0 | 33470.0 | 1.0 | 0 |

Oracle: 0,0382294 USD; Retrieved: 0,0526262 USD; total final 0,0908556 USD. Coste por respuesta utilizable: Oracle NA (ninguna), Retrieved 0,0526262 USD (todo el brazo / 1). Latencia cliente p50 2,892 s y 3,231 s; p95 empírico 3,881 s y 3,946 s, con N=12 por condición. No es latencia E2E: recuperación local se midió aparte. En N pequeños p95 suele coincidir con el máximo; p99 se deja NA si N<100. No se inventan memoria/CPU/GPU.

Cierre acumulado documentado: 247 intentos, 245 completados, 2 fallos; uso conocido 0,308822657 USD en ledger adicional, una solicitud histórica sin uso conocido. Piloto anterior 0,0098648 USD separado: suma de estimaciones conocidas 0,318687457 USD, sin duplicar snapshots ni considerarla factura. El piloto inicial también tiene un fallo sin uso reportado: no se imputa cero a ese dato. Reservas 1,527514516 USD no son gasto. Esta evaluación añade **0 USD de inferencia**. Consultar el snapshot final y registros de fase; no se imputan los usos desconocidos a cero.

## No evaluable y exclusiones

- **clinical_end_to_end_accuracy**: NA. No hay adjudicación clínica humana independiente de respuestas.
- **human_faithfulness**: NA. Cero revisiones humanas de las salidas.
- **clinical_hallucination_rate**: NA. No existe anotación clínica exhaustiva de afirmaciones; no inferirla de citas válidas o de ausencia de alarmas.
- **global_unsupported_claim_rate**: NA. Los experimentos tienen unidades y referencias distintas; solo P2 e IDs tienen juicios parciales por afirmación.
- **final_claim_hallucination_rate**: NA. Inspección final por respuesta y motivos, sin juicios exhaustivos por afirmación.
- **final_citation_semantic_precision**: NA. Citas técnicas anotadas; no juicio exhaustivo de cada enlace afirmación-cita.
- **final_citation_semantic_recall**: NA. No inventario exhaustivo de evidencias necesarias y enlaces respaldados.
- **final_condition_preservation**: NA. No etiquetas exhaustivas por condición de salida; componentes/anclas no son sustituto.
- **final_negation_preservation**: NA. Solo inspecciones específicas; ausencia de pérdida crítica no es recall de negaciones.
- **final_uncertainty_preservation**: NA. Sin anotación exhaustiva; IDs registra un caso parcial.
- **final_recommendation_strength_preservation**: NA. Sin referencia evaluada exhaustivamente por unidad de fuerza.
- **ROC_AUC_sufficiency**: NA. No probabilidades continuas comparables; etiquetas de estado no son probabilidades.
- **PR_AUC_sufficiency**: NA. No probabilidades continuas; disponible solo AP NLI sintético.
- **actual_end_to_end_latency**: NA. Recuperación y generación medidas por separado, sin cronometraje conjunto.
- **current_CPU_GPU_memory**: NA. No registro homogéneo comparable en estas ejecuciones; no nuevas mediciones.
- **actual_AWS_invoice_cost**: NA. Costes estimados desde uso/tarifas archivadas; una solicitud histórica sin uso conocido.
- **mandatory_condition_context_coverage**: NA. Referencias incluyen condiciones pero no juicios exhaustivos binarios por condición; anclas de componentes no se convierten en cobertura semántica de condiciones.
- **section_retrieval_precision_recall**: NA. Secciones no juzgadas exhaustivamente como unidades relevantes.
- **chunk_retrieval_precision_recall**: NA. Benchmark previo anota páginas; segmento final distinto de chunk del corpus general.
- **semantic_fragment_redundancy**: NA. Solo identidad de página/segmento disponible; no juicios de redundancia semántica.
- **independent_pure_FTS_embedding_RRF_comparison**: NA. Solo ranking final top5 guardado; rangos de candidatos seleccionados no reconstruyen topK completos.
- **holdout_performance**: NA. Holdout protegido expresamente excluido: no abierto ni evaluado.
- **constrained_IDs_backend_quote_exactness**: NA. No representación resuelta aceptada; texto backend no es autoría del modelo.

Se excluyen holdout, duplicados/snapshots superseded como réplicas independientes, seis controles y dos casos future_abstention del benchmark de ranking (30 casos totales, 22 con etiquetas de recuperación), labels clínicos indeterminados en detección de incompatibilidad, unknown de matrices selectivas y errores de proveedor de métricas de contenido recibido. Todos quedan declarados: no se borran del denominador de disponibilidad. En IDs se reportan cinco no ejecutados, no cinco fallos. La disponibilidad parcial de Nova sobre referencias humanas no es unknown observado.

## Respuestas para la defensa

1. **Precision del sistema:** no una cifra global. Suficiencia Nova P0: 11/12=91,67% en su muestra mixta preregistrada de 24; el challenge150 y el experimento final son tareas distintas. Retrieved final tiene precisión de decisión 8/8, sin acreditar corrección o utilidad de contenido.
2. **Recall:** Nova P0 11/11=100%; Retrieved final, decisión de responder 8/9=88,89%. No extrapolables a sensibilidad clínica.
3. **F1:** Nova P0 22/23=95,65%; decisión Retrieved final 16/17=94,12%. No es F1 de afirmaciones correctas.
4. **Accuracy:** Nova P0 23/24=95,83%; estado Retrieved 11/12=91,67%; utilidad documental final mucho menor.
5. **Recuperación:** final Hit@3 8/8, MRR 0,9375, segmentos 9/9 y componentes 20/20; benchmark previo A–D por separado.
6. **Generadores:** Qwen 0/13 contratos; Nova P2 5/6 guiado, 4/6 neutral; micro Nova 1/3 positivos IA, Haiku tres modalidades 3/3, Strict falla un negativo; final Haiku 4/12 y 6/12 contratos.
7. **Comparaciones válidas:** únicamente las emparejadas dentro de dataset/contextos definidos. No ranking global de modelos.
8. **Afirmaciones no fundamentadas:** tasa global NA; P2 0/4 por variante según IA, IDs 1/2 parcial. No prueba ausencia de alucinación clínica.
9. **Citas:** 0/19 Oracle y 12/25 Retrieved exactas/resolubles; respaldo semántico por cita final NA.
10. **Abstención correcta:** final estado 4/4 y 3/3; motivo íntegro 3/4 y 3/3, según IA.
11. **Respuestas utilizables:** 0/8 Oracle y 1/9 Retrieved entre respondibles; por todas las consultas 0/12 y 1/12.
12. **Cuello de botella:** contrato de refs/citas y completitud, con una abstención innecesaria; diseño del contrato también contribuye.
13. **Coste/latencia:** final 0,0908556 USD; p50 2,892/3,231 s de inferencia, sin cronometraje E2E conjunto. Análisis nuevo sin coste AWS.
14. **NA:** métricas clínicas humanas, alucinación global, semántica de todas las citas, curvas de suficiencia, latencia E2E, recursos homogéneos y holdout, por falta de datos o restricción.
15. **Presentable:** las fracciones congeladas verificadas, matrices con cobertura, comparaciones emparejadas, ranking por nivel y costes estimados etiquetados.
16. **Límites:** desarrollo, referencias IA salvo suficiencia humana de 13 contextos, cero revisión humana de outputs, muestras pequeñas/dependientes y publicación única final. No generalización clínica, despliegue o autorización de generación.

## Reproducción y artefactos

Ejecutar Dental_AI_Model_Evaluation.ipynb de principio a fin con un kernel que tenga las versiones de requirements-evaluation.txt, o `python evaluation/offline_evaluation.py`. No importa módulos operativos, no accede a .env ni SDK AWS, no abre índices para recuperar, no hace inferencias. El lector solo admite artefactos de data y bloquea rutas holdout/protected/lockbox. input_manifest.json registra SHA-256 de cada archivo leído y los verifica al terminar. Las figuras se exportan en PNG 300 dpi y SVG. Los cuadros completos y comparaciones están en los CSV; los juicios originales permanecen intactos.

## Tabla ejecutiva final

| Métrica | Valor | Numerador | Denominador | Dataset | Modelo | Tipo de referencia | Limitación |
| --- | --- | --- | --- | --- | --- | --- | --- |
| precision | 0.9166666666666666 | 11.0 | 12.0 | P0_24/all_preregistered | Nova2 | mixta preregistrada: reglas sintéticas y extractos documentales IA | Solo decisiones explícitas; unknown excluido y contado por separado. F1/F2: denominador algebraico, no N muestral. |
| recall_sensitivity | 1.0 | 11.0 | 11.0 | P0_24/all_preregistered | Nova2 | mixta preregistrada: reglas sintéticas y extractos documentales IA | Solo decisiones explícitas; unknown excluido y contado por separado. F1/F2: denominador algebraico, no N muestral. |
| accuracy | 0.9583333333333334 | 23.0 | 24.0 | P0_24/all_preregistered | Nova2 | mixta preregistrada: reglas sintéticas y extractos documentales IA | Solo decisiones explícitas; unknown excluido y contado por separado. F1/F2: denominador algebraico, no N muestral. |
| F1 | 0.9565217391304348 | 22.0 | 23.0 | P0_24/all_preregistered | Nova2 | mixta preregistrada: reglas sintéticas y extractos documentales IA | Solo decisiones explícitas; unknown excluido y contado por separado. F1/F2: denominador algebraico, no N muestral. |
| hit_rate@3 | 1.0 | 8.0 | 8.0 | final_original8_segments | reranking | provisional IA; sin revisión humana de salidas | Relevancia binaria. No anotado=sin crédito, no juicio de irrelevancia; duplicados sin crédito adicional; P@K divide por K aun si faltan resultados. Referencias no exhaustivas. |
| MRR@10 | 0.9375 | 7.5 | 8.0 | final_original8_segments | reranking | provisional IA; sin revisión humana de salidas | Relevancia binaria. No anotado=sin crédito, no juicio de irrelevancia; duplicados sin crédito adicional; P@K divide por K aun si faltan resultados. Referencias no exhaustivas. |
| correct_abstention_rate | 1.0 | 4.0 | 4.0 | final12_oracle | Haiku4.5_native_JSON | provisional IA; sin revisión humana de salidas | Estado de salida; corrección semántica se mide aparte |
| schema_compliance | 1.0 | 12.0 | 12.0 | final12_oracle | Haiku4.5_native_JSON | validación técnica determinista |  |
| contract_compliance | 0.3333333333333333 | 4.0 | 12.0 | final12_oracle | Haiku4.5_native_JSON | validación técnica determinista |  |
| usable_positive_rate | 0.0 | 0.0 | 8.0 | final12_oracle | Haiku4.5_native_JSON | provisional IA; sin revisión humana de salidas | Juicio por respuesta/contexto; no tasa de afirmaciones ni revisión humana |
| original8_complete_grounded | 0.75 | 6.0 | 8.0 | final12_oracle | Haiku4.5_native_JSON | provisional IA; sin revisión humana de salidas |  |
| abstention_reason_fidelity | 0.75 | 3.0 | 4.0 | final12_oracle | Haiku4.5_native_JSON | provisional IA; sin revisión humana de salidas |  |
| correct_abstention_rate | 1.0 | 3.0 | 3.0 | final12_retrieved | Haiku4.5_native_JSON | provisional IA; sin revisión humana de salidas | Estado de salida; corrección semántica se mide aparte |
| schema_compliance | 1.0 | 12.0 | 12.0 | final12_retrieved | Haiku4.5_native_JSON | validación técnica determinista |  |
| contract_compliance | 0.5 | 6.0 | 12.0 | final12_retrieved | Haiku4.5_native_JSON | validación técnica determinista |  |
| usable_positive_rate | 0.1111111111111111 | 1.0 | 9.0 | final12_retrieved | Haiku4.5_native_JSON | provisional IA; sin revisión humana de salidas | Juicio por respuesta/contexto; no tasa de afirmaciones ni revisión humana |
| original8_complete_grounded | 0.75 | 6.0 | 8.0 | final12_retrieved | Haiku4.5_native_JSON | provisional IA; sin revisión humana de salidas |  |
| abstention_reason_fidelity | 1.0 | 3.0 | 3.0 | final12_retrieved | Haiku4.5_native_JSON | provisional IA; sin revisión humana de salidas |  |
| citation_exact_resolvable_rate | 0.0 | 0.0 | 19.0 | final12_oracle | Haiku4.5_native_JSON | validación técnica determinista | No prueba pertinencia o respaldo semántico; citas entre sí dependientes |
| citation_exact_resolvable_rate | 0.48 | 12.0 | 25.0 | final12_retrieved | Haiku4.5_native_JSON | validación técnica determinista | No prueba pertinencia o respaldo semántico; citas entre sí dependientes |
