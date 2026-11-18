import json
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from phoenix.otel import register
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from src.graph.workflow import build_async_workflow
from src.tools import KnowledgeRAGService
from fastapi.responses import RedirectResponse

load_dotenv()

register(
    project_name="Knowledge-RAG-system",
    endpoint=os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006/v1/traces"),
    auto_instrument=True,
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs("data", exist_ok=True)
    KnowledgeRAGService.get_instance()

    async with AsyncSqliteSaver.from_conn_string("data/checkpoints.db") as checkpointer:
        await checkpointer.setup()
        app.state.graph = build_async_workflow(checkpointer)
        yield

api = FastAPI(
    title="Knowledge RAG API",
    description="Citation-backed UPSC Polity & Governance RAG engine with LangGraph persistence.",
    version="1.0.0",
    lifespan=lifespan,
)

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question")
    thread_id: str = Field(default="default_session", description="Conversation thread ID")

@api.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")

@api.get("/health")
async def health_check():
    generator = KnowledgeRAGService.get_instance()
    return{
        "status": "ok",
        "chromadb_chunks": generator.retriever.dense_store.collection.count(),
        "bm25_chunks": len(generator.retriever.bm25_index.corpus_chunks),
    }

@api.post("/query")
async def query_rag(req: QueryRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    try:
        result = await api.state.graph.ainvoke({"query": req.query}, config=config)
        return {
            "thread_id": req.thread_id,
            "answer": result.get("final_response"),
            "is_verified": result.get("is_verified", False),
            "citations": result.get("citations", []),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

@api.post("/query/stream")
async def stream_rag(req: QueryRequest):
    config = {"configurable": {"thread_id": req.thread_id}}

    async def event_generator():
        try:
            async for event in api.state.graph.astream_events(
                {"query": req.query}, config=config, version="v2"
            ):
                kind = event["event"]
                node = event.get("metadata", {}).get("langgraph_node", "")

                if kind == "on_chain_start" and node in {
                    "contextualize",
                    "retrieve_generate",
                    "verify",
                    "reformulate_query",
                    "format_final_response",
                }:
                    payload = json.dumps({"type": "status", "node": node})
                    yield f"data: {payload}\n\n"

                elif kind == "on_chain_end" and node == "format_final_response":
                    output = event.get("data", {}).get("output", {})
                    payload = json.dumps({
                        "type": "final",
                        "final_response": output.get("final_response"),
                    })
                    yield f"data: {payload}\n\n"

            yield "data: [DONE]\n\n"
        except Exception as exc:
            err_payload = json.dumps({"type": "error", "detail": str(exc)})
            yield f"data: {err_payload}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")