"""Shared Ollama model factory for every chapter demo.

All demos in this app talk to a locally running Ollama server:
  - chat model : llama3.2        (tool calling + streaming)
  - embeddings : nomic-embed-text (768-dim document/query embeddings)

Start Ollama first:
    ollama pull llama3.2
    ollama pull nomic-embed-text
    ollama serve   # usually already running as a service
"""

from __future__ import annotations

import os

import httpx
from langchain_ollama import ChatOllama, OllamaEmbeddings

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:1b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")


def get_chat_model(temperature: float = 0.1, **kwargs) -> ChatOllama:
    """Return the shared llama3.2 chat model.

    A low default temperature keeps tool-calling deterministic enough
    to demo reliably; individual pages override it when creativity helps.
    """
    return ChatOllama(
        model=CHAT_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        **kwargs,
    )


def get_embeddings() -> OllamaEmbeddings:
    """Return the shared nomic-embed-text embedding model."""
    return OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)


def ollama_health() -> tuple[bool, list[str], str]:
    """Ping the Ollama server.

    Returns (reachable, installed_model_names, error_message). The home
    page uses this to give the reader an actionable setup checklist
    instead of a stack trace.
    """
    try:
        resp = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3.0)
        resp.raise_for_status()
        names = [m["name"] for m in resp.json().get("models", [])]
        return True, names, ""
    except Exception as exc:  # noqa: BLE001 - report anything to the UI
        return False, [], str(exc)


def missing_models() -> list[str]:
    """Return required models that are not yet pulled."""
    ok, names, _ = ollama_health()
    if not ok:
        return [CHAT_MODEL, EMBED_MODEL]
    have = {n.split(":")[0] for n in names}
    return [m for m in (CHAT_MODEL, EMBED_MODEL) if m.split(":")[0] not in have]
