

from typing import TypedDict, Annotated, List, Optional
from langchain_core.documents import Document



class AgentState(TypedDict):
    query: str
    chat_history: List[dict]
    contextualized_query: str
    documents: List[Document]
    draft_answer: str
    is_verified: bool
    retry_count: int
    final_response: str