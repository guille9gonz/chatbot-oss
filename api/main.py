from typing import Optional, Literal
from fastapi import FastAPI, HTTPException, Body
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import httpx

from api.core.llm import ChatMessage, OllamaError, ensure_ollama_ready, chat_stream
from api.core.vectorstore import query_similar
from api.rag.ingest import ingest_dir_async

app = FastAPI(title="Chatbot OSS API")

class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    model: Optional[str] = None
    mode: Literal["chat"] = "chat"

class RAGRequest(BaseModel):
    question: str
    k: int = 3
    model: Optional[str] = None

# Comprobar estado de la API
@app.get("/health")
async def health():
    return {"status": "ok"}

# Comprobar estado de Ollama
@app.get("/health/ollama")
async def health_ollama():
    await ensure_ollama_ready()
    return {"ollama": "ok"}


@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        resp = await chat_stream(req.messages, model=req.model)
        async def event_stream():
            # Iterador asíncrono de httpx -> Devuelve cada línea según llega (Ollama manda cada token como JSON línea a línea)
            async for line in resp.aiter_lines():
                if line:
                    yield f"data: {line}\n\n"

        # Recibe un generador (event_stream) y va enviando los yield al cliente
        return StreamingResponse(event_stream(), media_type="text/event-stream")
    
    except (OllamaError, httpx.HTTPError) as exc:
        raise HTTPException(status_code=502, detail=f"Ollama error: {exc}")
    

# ===== RAG =====
@app.post("/ingest_dir")
async def ingest_dir(path: str = Body(..., embed=True, description="Carpeta con .txt/.md en WSL")):
    added = await ingest_dir_async(path)
    return {"status": "ok", "chunks_added": added, "path": path}


def _build_context_prompt(question: str, hits) -> list[ChatMessage]:
    docs = hits["documents"][0]
    metas = hits["metadatas"][0]
    blocks = []

    for i, (doc, meta) in enumerate(zip(docs, metas), start=1):
        src = meta.get("source", "desconocido")
        blocks.append(f"[{i}] Fuente: {src}\n{doc}\n")
    context = "\n---\n".join(blocks)

    system = ChatMessage(
        role="system",
        content=(
            "Eres un asistente que responde usando EXCLUSIVAMENTE el contexto dado.\n"
            "Si la respuesta no está en el contexto, di: 'No encuentro esa información en los documentos'.\n"
            "Cita las fuentes con [n] cuando corresponda."
        )
    )

    user = ChatMessage(
        role="user",
        content=f"Contexto: {context}\n\nPregunta: {question}\n\nResponde en español."
    )
    return system, user


@app.post("/chat_rag")
async def chat_rag(req: RAGRequest):
    hits = query_similar(req.question, n_results=req.k)
    messages = _build_context_prompt(req.question, hits)

    try:
        resp = await chat_stream(messages, model=req.model)
        async def event_stream():
            async for line in resp.aiter_lines():
                if line:
                    yield f"data: {line}\n\n"
        return StreamingResponse(event_stream(), media_type="text/event-stream")
    
    except (OllamaError, httpx.HTTPError) as exc:
        raise HTTPException(status_code=502, detail=f"Ollama error: {exc}")
