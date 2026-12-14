"""All settings in one place. Values come from .env, with safe defaults."""
import os

from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://rag:rag@localhost:5433/rag")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "phi4-mini")

CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "40"))
TOP_K = int(os.getenv("TOP_K", "5"))

# Share of the new words in an answer sentence that the cited text must contain (0 to 1).
SUPPORT_MIN_OVERLAP = float(os.getenv("SUPPORT_MIN_OVERLAP", "0.5"))

EMBED_DIM = 768  # must match vector(768) in db/schema.sql
