# Adjudicación pendiente

`data/holdout_v1_ai_provisional.json` conserva 16 pares reservados con preguntas distintas,
redactadas individualmente tras inspección del texto. No se han ejecutado predicciones
sobre ellos ni se han usado para ajustar prompts, reglas o umbrales.

Se mantienen cuatro documentos, páginas distintas de desarrollo y distancia de al menos
una página respecto a las usadas históricamente. La reserva está dominada por bibliografía
y consultas de lectura documental. Es útil para negativos difíciles de referencia y
fragmentación, pero no representa la distribución clínica de uso. No demuestra separación
de secciones ni ausencia de similitud semántica residual.

Etiquetas IA: 13 clínicamente indeterminados y 3 compatibles; fuentes 12 sin restricción,
2 compatibles y 2 incompatibles; suficiencia 6 suficientes y 10 insuficientes. Los positivos
son mayormente consultas documentales, no autorización de recomendaciones clínicas.
Ninguna anotación está verificada por humanos. El autor IA también participó en desarrollo:
no se presenta como evaluación ciega ni gold standard.

Archivo de trabajo: `data/holdout_clinical_adjudication.csv`. Cada fila incluye consulta,
fragmento íntegro, documento, página, referencia IA y columnas de adjudicación vacías.
Un revisor deberá inspeccionar la página original y las páginas contiguas necesarias,
registrar etiquetas propias, identidad, fecha y motivo. Mantener indeterminado cuando
no pueda decidirse. La revisión de una referencia no convierte el documento completo
en verificado. Un segundo revisor puede resolver desacuerdos de forma documentada.

Guardar una copia versionada de la adjudicación; no reemplazar el JSON original ni sus
etiquetas IA. No aceptar predicciones V2/V3, NLI o LLM como referencia clínica. El CSV
no se importa automáticamente a los metadatos ni a Generation Guard.

Para desarrollar respuestas sobre material clínico se ha preparado un paquete adicional,
separado del holdout: `data/review_packets/clinical_v3/`. Tiene seis consultas de desarrollo,
plan de componentes, fuentes y dos originales ingleses. Todas las aprobaciones están
pendientes. Consulte GROUNDED_CLINICAL_QA.md antes de completar/importar el registro.
Los borradores v1/v2 son históricos; v3 corresponde al contrato de selección y hashes vigente.
