"""All settings in one place, read from environment variables.

Keeping config here means the same code runs on your laptop and inside
Docker: only the environment changes (e.g. OLLAMA_URL).
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Where Ollama is listening. Inside Docker Compose it is the "ollama" service
# name. Use 127.0.0.1, not "localhost": Windows tries the IPv6 address for
# localhost first, and Ollama doesn't answer there, so every call waits 2 seconds.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")

# The model that writes answers, and the model that turns text into vectors.
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.5:9b-q4_K_M")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# Let reasoning models think before answering? Slower but sometimes better.
THINK = os.getenv("THINK", "false").lower() == "true"

# How much text (in tokens) the model can see at once. Ollama's default can be
# small, and it cuts off long prompts without an error, so a report with many
# sources would silently lose some of them. Bigger uses more graphics memory.
NUM_CTX = int(os.getenv("NUM_CTX", "16384"))

# Where the vector database saves itself on disk.
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", BASE_DIR / "data" / "chroma"))
COLLECTION = os.getenv("COLLECTION", "scout_docs")

# Folder of documents to ingest by default.
DOCS_DIR = Path(os.getenv("DOCS_DIR", BASE_DIR / "data" / "docs"))

# Chunking: how many characters per chunk, and how much neighbouring
# chunks overlap so a sentence cut at a boundary still appears whole once.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# How many chunks to retrieve per question.
TOP_K = int(os.getenv("TOP_K", "5"))

# Let the model judge every sentence of a new document: is it an order to an AI?
# About a quarter of a second per sentence, once. Off: only the plain-code check.
CHECK_ORDERS = os.getenv("CHECK_ORDERS", "true").lower() == "true"

# Research: the most sub-questions the planner may ask, and how many chunks
# the researcher fetches for each one.
MAX_SUBQUESTIONS = int(os.getenv("MAX_SUBQUESTIONS", "5"))
RESEARCH_K = int(os.getenv("RESEARCH_K", "4"))

# The built web page (see web/). The API serves it at "/" when it exists.
WEB_DIR = Path(os.getenv("WEB_DIR", BASE_DIR / "web" / "dist"))
