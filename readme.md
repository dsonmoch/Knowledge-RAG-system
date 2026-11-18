# Knowledge-RAG-System

A production-grade, self-correcting Retrieval-Augmented Generation (RAG) engine and Model Context Protocol (MCP) server built for grounded question-answering over multi-document PDF archives (Indian Polity & Current Affairs).

## Architecture

```text
PDF Ingestion (PyMuPDF4LLM + Incremental Hashing)
       │
       ▼
Hybrid Retrieval (ChromaDB Dense + BM25Okapi Sparse)
       │
       ▼
Reciprocal Rank Fusion (RRF) ──► FlashRank Cross-Encoder Reranking (Threshold >= 0.05)
       │
       ▼
Stateful LangGraph Agent (AsyncSqliteSaver Checkpoints)
  ├─► contextualize (Follow-up resolution)
  ├─► retrieve_generate (Structured Pydantic GroundedAnswer via Gemini)
  ├─► verify (Deterministic verbatim substring quote guardrail)
  └─► reformulate_query (Self-correcting retry loop on verification failure)
       │
       ├──► FastAPI Server (/query, /query/stream SSE, /health)
       ├──► FastMCP Server (MCP Tool Integration)
       └──► Arize Phoenix (OpenTelemetry Tracing)