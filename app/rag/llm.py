from __future__ import annotations

import httpx

from . import config

_client = httpx.Client(base_url=config.OLLAMA_URL, timeout=600)


def embed(texts: list[str], batch: int = 16) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), batch):
        r = _client.post("/api/embed", json={"model": config.EMBED_MODEL, "input": texts[i:i + batch]})
        r.raise_for_status()
        out += r.json()["embeddings"]
    return out


def chat(system: str, user: str, num_ctx: int = 8192) -> str:
    r = _client.post("/api/chat", json={
        "model": config.LLM_MODEL,
        "stream": False,
        # num_ctx явно, иначе ollama молча режет промпт; num_predict - модель иногда зацикливается
        "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": 256},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    })
    r.raise_for_status()
    return r.json()["message"]["content"].strip()
