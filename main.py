from src.tools import KnowledgeRAGService

result_json = KnowledgeRAGService.lookup_historical_data.invoke("sengol?")

print(result_json)