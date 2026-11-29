import os

PG_DSN = os.environ.get("PG_DSN", "postgresql://rag:rag@localhost:5433/rag")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "bge-m3")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen2.5:3b")
DOCS_DIR = os.environ.get("DOCS_DIR", "/data/docs")
EVAL_DIR = os.environ.get("EVAL_DIR", "/data/eval")
RESULTS_DIR = os.environ.get("RESULTS_DIR", "/results")

CHUNK_MAX_CHARS = int(os.environ.get("CHUNK_MAX_CHARS", "900"))
CHUNK_OVERLAP_CHARS = int(os.environ.get("CHUNK_OVERLAP_CHARS", "150"))

CANDIDATES = 50
RRF_K = 60
RRF_W_FTS = float(os.environ.get("RRF_W_FTS", "0.3"))
TOP_K = 5
