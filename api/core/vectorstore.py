import chromadb
from chromadb.utils import embedding_functions
import os
from dotenv import load_dotenv

load_dotenv()
EMBEDDINGS_MODEL = os.getenv("EMBEDDINGS_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# ===== Crear cliente de ChromaDB y definir colección =====
chroma_client = chromadb.Client()

collection = chroma_client.get_or_create_collection(
    name="docs",
    embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDINGS_MODEL
    )
)

def add_document(doc_id: str, text: str):
    """Guarda un documento en la colección"""
    collection.add(documents=[text], ids=[doc_id])

def query_similar(text: str, n_results: int = 3):
    """Busca documentos similares al texto dado"""
    return collection.query(
        query_texts=[text],
        n_results=n_results,
        include=["documents", "metadatas", "distances"])