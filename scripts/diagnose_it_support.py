"""Temporary diagnostic: repeat the IT-support hours question against Ollama.

Retrieves once, then replays the same sources and sampling options with three
message setups. Prints raw model messages. Does not write conversation data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_settings
from app.embeddings import OllamaEmbedder, post_ollama_json
from app.generation import build_chat_messages
from app.retrieval import retrieve
from app.vectorstore import VectorStore

QUESTION = "Wie viele Stunden pro Tag ist der IT-Support erreichbar?"
RUNS = 5


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    settings = load_settings()
    embedder = OllamaEmbedder(settings)
    timeout = httpx.Timeout(
        connect=10.0,
        read=settings.ollama_timeout_seconds,
        write=60.0,
        pool=10.0,
    )
    client = httpx.Client(timeout=timeout)
    print("Retrieving sources...", flush=True)
    try:
        store = VectorStore.open(settings)
        hits = retrieve(QUESTION, store, embedder, settings.top_k)
    finally:
        embedder.close()

    if not hits:
        print("No chunks retrieved.")
        client.close()
        return 1

    produced = build_chat_messages(QUESTION, hits, history=None)
    system_message = produced[0]
    user_message = produced[-1]
    sources_only = [user_message]
    with_system = [system_message, user_message]
    configs = [
        ("sources_only", sources_only, False),
        ("system_prompt", with_system, False),
        ("system_prompt_thinking", with_system, True),
    ]

    print(f"model={settings.chat_model} temperature={settings.temperature} num_ctx={settings.num_ctx}")
    print(f"question={QUESTION}")
    print(f"retrieved={len(hits)} top_k={settings.top_k}")
    for index, hit in enumerate(hits, start=1):
        print(f"  [{index}] {hit.filename} page {hit.page}-{hit.page_end} distance={hit.distance:.4f}")
    print(f"user_message_chars={len(user_message['content'])}")
    print()

    for name, messages, think in configs:
        print(f"===== {name} think={think} runs={RUNS} =====")
        for run in range(1, RUNS + 1):
            print(f"Requesting {name} run {run}/{RUNS} think={think}...", flush=True)
            data = post_ollama_json(
                client,
                f"{settings.ollama_url}/api/chat",
                {
                    "model": settings.chat_model,
                    "messages": messages,
                    "think": think,
                    "stream": False,
                    "options": {
                        "temperature": settings.temperature,
                        "num_ctx": settings.num_ctx,
                    },
                },
                retries=settings.ollama_max_retries,
                backoff_seconds=settings.ollama_retry_backoff_seconds,
                operation="chat",
            )
            message = data.get("message") if isinstance(data.get("message"), dict) else {}
            print(f"--- {name} run {run} ---")
            thinking = message.get("thinking")
            if thinking:
                print("THINKING:")
                print(thinking)
            print("CONTENT:")
            print(message.get("content") or "")
            print()
    client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
