from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import os

# ===== Cargar modelo de embeddings =====
load_dotenv()
EMBEDDINGS_MODEL = os.getenv("EMBEDDINGS_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
embed_model = SentenceTransformer(EMBEDDINGS_MODEL)

def embed_text(text: str) -> list[float]:
    """Vectoriza un texto"""
    return embed_model.encode([text])[0].tolist()