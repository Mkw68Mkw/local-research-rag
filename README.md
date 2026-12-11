# Local research RAG

A small local retrieval-augmented generation service for research PDFs. It extracts text with PyMuPDF, stores chunks in ChromaDB, embeds them with Ollama, and answers questions through FastAPI. Open WebUI can connect to the OpenAI-compatible API.

Inference stays on this machine. No cloud model API is required.

## Layout


| Path                 | Role                                        |
| -------------------- | ------------------------------------------- |
| `app/ingestion.py`   | PDF extraction, chunking, and index updates |
| `app/embeddings.py`  | Batched calls to Ollama `/api/embed`        |
| `app/vectorstore.py` | Persistent Chroma collection                |
| `app/retrieval.py`   | Query embedding and top-k search            |
| `app/generation.py`  | Grounded answers and citation checks        |
| `app/main.py`        | FastAPI and OpenAI-compatible routes        |
| `scripts/ingest.py`  | Index `data/pdfs/`                          |
| `data/pdfs/`         | Source PDFs                                 |
| `data/chroma/`       | Local vector database                       |


Chunking uses a small Unicode word-and-punctuation tokenizer. Counts are approximate, not Qwen BPE tokens, and they work for German and English without downloading a tokenizer. A chunk can cover more than one page; `page` and `page_end` keep that span.

`similarity` in retrieval responses is `1 - cosine distance`, clamped to 0–1. It is not a calibrated confidence score.

## Setup (Windows PowerShell)

From the project directory:

Python 3.11 or newer is required. The commands below use the installed 3.12 interpreter. If you have 3.11, replace `py -3.12` with `py -3.11`.

```powershell
cd D:\workarea\Qwen_RAG
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

If activation is blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```



## Ollama models

Ollama should already be running at `http://localhost:11434`.

```powershell
ollama list
ollama pull qwen3:8b
ollama pull qwen3-embedding:0.6b
```

`ollama list` should show both `qwen3:8b` and `qwen3-embedding:0.6b`.

An RTX 3050 with 8 GB of VRAM can run these models, but not always at the same time. Ollama will load the embedding model during indexing and the chat model during answers, which makes the first request after a switch slower. If generation runs out of memory, set `NUM_CTX=4096` in `.env`. You can also keep only one model loaded:

```powershell
ollama set OLLAMA_MAX_LOADED_MODELS=1
```

If `ollama set` is not available in your Ollama version, set the user environment variable `OLLAMA_MAX_LOADED_MODELS` to `1` and restart Ollama.

## Index PDFs

Copy PDF files into `data\pdfs`. Subfolders are included. Then:

```powershell
python scripts\ingest.py
```

The script skips PDFs whose bytes have not changed, skips a second copy of the same file bytes, reindexes a changed file, and deletes chunks whose file is gone. Empty and unreadable PDFs are skipped with a warning.

Changing `EMBEDDING_MODEL`, `CHUNK_SIZE_TOKENS`, or `CHUNK_OVERLAP_TOKENS` makes the existing collection invalid. Delete the index and ingest again:

```powershell
Remove-Item -Recurse -Force data\chroma
python scripts\ingest.py
```



## Start the API

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

`0.0.0.0` is intentional. A Dockerized Open WebUI cannot reach a server bound only to `127.0.0.1`.

Check the process:

```powershell
Invoke-RestMethod http://localhost:8000/health
```

`status` is `ok` when the API is up. `ollama_reachable` reports whether Ollama answered.

## Example RAG request

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/rag/query `
  -Headers @{ Authorization = "Bearer local-dev-key" } `
  -ContentType "application/json" `
  -Body '{"question":"What is the main finding?","top_k":5}'
```

Retrieval only, for debugging:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/rag/retrieve `
  -Headers @{ Authorization = "Bearer local-dev-key" } `
  -ContentType "application/json" `
  -Body '{"query":"What is the main finding?","top_k":5}'
```

OpenAI-compatible chat:

```powershell
$body = @{
  model = "zhaw-rag"
  messages = @(
    @{ role = "user"; content = "What is the main finding?" }
  )
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post -Uri http://localhost:8000/v1/chat/completions `
  -Headers @{ Authorization = "Bearer local-dev-key" } `
  -ContentType "application/json" `
  -Body $body
```

Every chat request embeds the latest user message and retrieves passages before generation. A short follow-up such as "why?" is combined with the previous user message for retrieval. Earlier user and assistant turns are sent to the chat model as conversation context. Client system messages are not forwarded, so a system prompt cannot turn off grounding.

The model is instructed to answer only from the retrieved passages, to cite them as `[1]` or `[2]`, and to keep the question language. Citation numbers that do not match a retrieved passage are removed. The response always ends with a source list of filename and page. If retrieval finds nothing, the API says the information could not be found and does not call the chat model.

`stream: true` returns Server-Sent Events (`chat.completion.chunk` frames and a final `data: [DONE]`). The answer is citation-checked before those frames are sent. `stream: false` returns a normal chat completion. Thinking is disabled with Ollama's top-level `think: false` field.

## Open WebUI

Use the key from `.env` (`local-dev-key` unless you change `API_KEY`). The model id is `zhaw-rag`.

### Open WebUI on the same Windows machine

1. Start this API with the command above.
2. In Open WebUI, open **Admin Settings → Connections → OpenAI**.
3. Set the API URL to uvicorn app.main:app --host 0.0.0.0 --port 8000.
4. Set the API key to `local-dev-key`.
5. Save, then start a chat with the model `zhaw-rag`.



### Open WebUI in Docker

From inside the container, `localhost` is the container itself, not Windows. Point Open WebUI at the host:

- URL: `http://host.docker.internal:8000/v1`
- Key: `local-dev-key`

Example:

```powershell
docker run -d --name open-webui -p 3000:8080 `
  -e OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1 `
  -e OPENAI_API_KEY=local-dev-key `
  ghcr.io/open-webui/open-webui:main
```

Open `http://localhost:3000`. If the model list is empty, add the connection in the admin UI with the same URL and key, then refresh models. This FastAPI process must stay bound to `0.0.0.0` so Docker can reach it.

This service calls Ollama at `http://localhost:11434` on the Windows host. That address is correct while Uvicorn runs on the host. Do not point this app's `OLLAMA_BASE_URL` at `host.docker.internal` unless you move the API into a container.

## Tests

```powershell
pytest
```

The tests build small PDFs, use a temporary Chroma directory, and mock Ollama. They do not pull models or index `data/pdfs`.

## Troubleshooting

**PowerShell** `curl` **does not behave like curl.** `curl` is an alias of `Invoke-WebRequest`. Use `Invoke-RestMethod`, or call `curl.exe`.

**The API key is rejected.** The default key is `local-dev-key`. Send `Authorization: Bearer local-dev-key`. Set `API_KEY` in `.env` to another value, or leave it empty to disable the check. Restart Uvicorn after changing `.env`.

`/health` **shows** `ollama_reachable: false`**.** Start the Ollama app and open `http://localhost:11434/api/tags` in a browser, or run:

```powershell
Invoke-RestMethod http://localhost:11434/api/tags
```

If that fails, Ollama is not listening. Confirm the tray app is running and that `OLLAMA_HOST` is not pointed somewhere else.

**Ingestion or chat returns "model not found".** Run `ollama pull qwen3:8b` and `ollama pull qwen3-embedding:0.6b`. The names must match `CHAT_MODEL` and `EMBEDDING_MODEL`.

**Open WebUI in Docker cannot connect, but the browser can.** The container must use `http://host.docker.internal:8000/v1`, and Uvicorn must use `--host 0.0.0.0`. Windows Firewall can block the port; allow inbound TCP 8000 for private networks if the container still cannot connect.

**The first answer is very slow or the GPU runs out of memory.** The 8 GB card may swap between the 8B chat model and the embedding model. Expect a pause on the first call after indexing. Lower `NUM_CTX` to `4096`, or set `OLLAMA_MAX_LOADED_MODELS=1` and restart Ollama.

**Answers are empty or contain a reasoning trace.** This app sends `think: false` on `/api/chat`. Restart the API after updating Ollama if that field is ignored. A leftover `<think>` block in the model text is stripped before the response is returned.

**The collection cannot be reused.** The error names the embedding model or chunk settings that were stored with the index. Delete `data\chroma` and run `python scripts\ingest.py` again.

**PDFs produce no chunks.** Scanned pages without a text layer have nothing to extract. The ingest log says the file was empty. OCR is not part of this project.