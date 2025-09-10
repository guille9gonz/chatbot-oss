"""
Cliente para hablar con Ollama desde FastAPI.

Incluye:
    - Carga de veriables desde .env
    - Esquemas tipados para mensajes
    - Comprobación de salud de Ollama
    - Chat en modo streaming y no-sream
    - Manejo de errores
"""

import os
import asyncio
import httpx

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, ValidationError
from dotenv import load_dotenv

# ===== Config =====
load_dotenv()
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("LLM_MODEL", "llama3.1:8b")


# ===== Modelos =====
class ChatMessage(BaseModel):
    """
    Estructura de mensaje para la API de Ollama
    role: "system" | "user" | "assistant"
    content: texto del mensaje
    """
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)

class OllamaError(RuntimeError):
    "Errores de comunicación con Ollama"


# ===== Asegurar disponibilidad de Ollama =====
async def ensure_ollama_ready(
        client: Optional[httpx.AsyncClient] = None,
        retries: int = 5,
        backoff_sec: float = 0.5
) -> None:
    """
    Comprueba que Ollama responde en /api/tags con reintentos exponenciales
    Lanza OllamaError si no está disponible
    """

    # Crea un AsyncClient si no se inyecta ninguno
    owns_client = client is None
    if owns_client:
        client = httpx.AsyncClient(timeout=5.0)
    
    try:
        # Guarda la última excepción ocurrida
        last_exc: Optional[Exception] = None

        # Intentos de conexión al endpoint
        for attempt in range(1, retries + 1):
            try:
                resp = await client.get(f"{OLLAMA_URL}/api/tags") # Petición GET
                resp.raise_for_status() # Lanza HTTPStatusError si el código es 4xx/5xx
                return
            
            # Guarda excepción si la hay y deja un tiempo hasta el próximo intento
            except Exception as exc:
                last_exc = exc
                await asyncio.sleep(backoff_sec * attempt)
        
        # Levanta error personalizado si fallan todos los intentos
        raise OllamaError(f"Ollama no responde en {OLLAMA_URL}/api/tags") from last_exc
    
    finally:
        # Si se creó un cliente propio (True) lo cierra
        if owns_client:
            await client.aclose()


# ===== Chat (stream y no-stream) =====
async def chat_stream(
        messages: List[ChatMessage],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        seed: Optional[int] = None
) -> httpx.Response:
    """
    Llama a /api/chat con steam=True y devuelve la respuesta de httpx
    Devuelve un stream de chunks, no el texto completo de golpe
    """

    use_model = (model or DEFAULT_MODEL).strip()

    # Cuerpo del JSON que se envía a Ollama
    payload: Dict[str, Any] = {
        "model": use_model,
        "messages": [m.model_dump() for m in messages], # Convierte cada mensaje en diccionario -> [{"role": 'user', "content": 'hola'}]
        "stream": True
    }

    # Parámetros opcionales (admitido por Ollama)
    if temperature is not None:
        payload["options"] = payload.get("options", {})
        payload["options"]["temperature"] = float(temperature)
    if top_p is not None:
        payload["options"] = payload.get("options", {})
        payload["options"]["top_p"] = float(top_p)
    if seed is not None:
        payload["options"] = payload.get("options", {})
        payload["options"]["seed"] = int(seed)

    # Crear cliente sin timeout (el streaming lleva tiempo) y hacer petición POST
    async with httpx.AsyncClient(timeout=None) as client:
        await ensure_ollama_ready(client)
        resp = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
        resp.raise_for_status()
        return resp

async def chat_once(
    messages: List[ChatMessage],
    *,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    seed: Optional[int] = None
) -> Dict[str, Any]:
    """
    Llama a /api/chat con stream=False y devuelve el JSON completo
    Se obtiene la respuesta de golpe en vez de por chunks
    """

    # Misma estructura que chat_stream pero con stream=False
    use_model = (model or DEFAULT_MODEL).strip()
    payload: Dict[str, Any] = {
        "model": use_model,
        "messages": [m.model_dump() for m in messages], # Convierte cada mensaje en diccionario -> [{"role": 'user', "content": 'hola'}]
        "stream": False
    }

    if temperature is not None:
        payload["options"] = payload.get("options", {})
        payload["options"]["temperature"] = float(temperature)
    if top_p is not None:
        payload["options"] = payload.get("options", {})
        payload["options"]["top_p"] = float(top_p)
    if seed is not None:
        payload["options"] = payload.get("options", {})
        payload["options"]["seed"] = int(seed)

    async with httpx.AsyncClient(timeout=None) as client:
        await ensure_ollama_ready(client)
        resp = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
        resp.raise_for_status()
        return resp.json()
    

# ===== Prueba rápida (python -m api.core.llm) =====
async def _selftest() -> None:
    try:
        print(f"Comprobando Ollama en {OLLAMA_URL} (modelo: {DEFAULT_MODEL})")
        await ensure_ollama_ready()
        print("OK")

        msgs = [
            ChatMessage(role="system", content="Eres un asistente de IA claro y conciso."),
            ChatMessage(role="user", content="Di 'hola mundo' en una línea.")
        ]

        # Prueba no-stream
        print("\n--- Respuesta no-stream ---")
        js = await chat_once(msgs)
        print(js.get("message", {}).get("content", ""))

        # Prueba stream (enseña solo 2 primeros chunks)
        print("\n--- Respuesta stream (primeros chunks) ---")
        resp = await chat_stream(msgs)
        shown = 0
        async for line in resp.aiter_lines():
            if line:
                print(line)
                shown += 1
            if shown >= 2:
                print("... (stream truncado en selftest)")
                break
    
    except (OllamaError, httpx.HTTPError, ValidationError) as exc:
        print("ERROR:", type(exc).__name__, str(exc))


if __name__ == "__main__":
    asyncio.run(_selftest())