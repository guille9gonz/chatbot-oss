import httpx
import asyncio
import json

API_URL = "http://localhost:8000/chat_rag"

def _extract_sse_data(line: str) -> str | None:
    """Limpia espacios y BOM devolviendo cada línea ya limpia y sin el 'data:' inicial"""
    s = line.lstrip("\ufeff").strip()
    if not s:
        return None
    if s.startswith("data:"):
        return s[5:].lstrip()
    return None


async def ask(question: str):
    async with httpx.AsyncClient(timeout=None) as client:
        # Llamada al endpoint
        async with client.stream(
            "POST",
            API_URL,
            headers={"Accept": "text/event-stream"},
            json={"question": question, "k": 3}
        ) as resp:
            
            # Gestión de errores de conexión
            if resp.status_code != 200:
                print("Error HTTP:", resp.status_code)
                print(await resp.aread())
                return
            
            # Limpia cada línea y extra el contenido de la respuesta del LLM
            async for line in resp.aiter_lines():
                data = _extract_sse_data(line)
                if data is None:
                    continue
                if data.strip() == "[DONE]":
                    break

                try:
                    js = json.loads(data)
                    content = js.get("message", {}).get("content", "")
                    if content:
                        print(content, end="", flush=True)
                except json.JSONDecodeError:
                    print(data, end="", flush=True)
    print()


if __name__ == "__main__":
    while True:
        q = input("Escribe tu pregunta (o 'salir' para terminar): ")
        if q.lower() == "salir":
            break
        asyncio.run(ask(q))