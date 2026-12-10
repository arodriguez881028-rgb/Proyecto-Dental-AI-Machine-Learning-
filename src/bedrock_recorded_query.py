"""Integración reproducible de extracciones Nova archivadas, sin llamadas AWS.

Solo para evaluar/reproducir las consultas manifestadas. En consultas nuevas
devuelve error de caché y el merge conserva el baseline, sin generar gasto.
"""
import copy
import json
from bedrock_research import OUT
from grounded_answers import digest
from query_understanding_semantic import LLMQueryUnderstanding


class RecordedJudge:
    def __init__(self,folder=OUT):
        suite=json.loads((folder/'P1_query_suite.json').read_text())
        rows={r['id']:r for r in [json.loads(l) for l in (folder/'P1_query_results.jsonl').read_text().splitlines()]}
        self.cache={c['input_messages_sha256']:(rows[c['id']],c['schema']) for c in suite['cases'] if c['id'] in rows}
        self.last_usage={}

    def request(self,messages,schema,max_tokens=256):
        if digest(messages) not in self.cache:raise ValueError('Consulta no incluida en experimento archivado')
        row,expected_schema=self.cache[digest(messages)]
        if schema!=expected_schema:raise ValueError('Esquema distinto del evaluado')
        self.last_usage={'archived_usage_not_new_consumption':row['usage']}
        return copy.deepcopy(row['prediction'])


class RecordedBedrockQueryUnderstanding(LLMQueryUnderstanding):
    def __init__(self,folder=OUT):super().__init__(RecordedJudge(folder))

    def understand(self,question):
        result=super().understand(question)
        return {**result,'method':'nova_recorded_query_extraction_v1','remote_calls':0,'archived_prediction':True}
