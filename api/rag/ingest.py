import os
import pathlib
import uuid
from typing import Iterable, List, Tuple
from dotenv import load_dotenv
from fastapi.concurrency import run_in_threadpool
from api.core.vectorstore import collection

load_dotenv()
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

# Lectura de fichero
def _read_text_file(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")

# Creación de chunks
def _chunk(text:str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    if size <= 0:
        return [text]
    
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)
        
        # Evitar bucles si el overlap es mayor que el size
        start = end if overlap >= size else max(end - overlap, 0)

        if start <= 0 and end >= len(text):
            break

    return chunks

# Cargar y devolver textos en formato (source, text)
def load_texts_from_dir(dir_path: str | pathlib.Path) -> Iterable[Tuple[str, str]]:
    p = pathlib.Path(dir_path)
    for file in p.rglob("*"):   # Recorre todos los archivos de la carpeta
        if file.suffix.lower() in {".txt", ".md"}:
            yield str(file), _read_text_file(file)


# Crear y añadir chunks a la colección
def ingest_texts(pairs: Iterable[Tuple[str, str]]) -> int:
    ids, docs, metas = [], [], []
    count = 0

    for src, text in pairs:
        for ch in _chunk(text):
            ids.append(str(uuid.uuid4())) # Genera un identificador aleatorio
            docs.append(ch)
            metas.append({"source": src})
            count += 1
    if docs:
        collection.add(ids=ids, documents=docs, metadatas=metas)
    return count

async def ingest_dir_async(dir_path: str) -> int:
    # Lanza la función síncrona en un hilo aparte y permite usarla con await
    return await run_in_threadpool(lambda: ingest_texts(load_texts_from_dir(dir_path)))