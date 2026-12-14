# Local research RAG

A local retrieval-augmented generation service for PDFs. FastAPI retrieves passages from ChromaDB and asks Ollama for a grounded answer. Open WebUI connects to the OpenAI-compatible API. Embeddings stay on the local Ollama instance.

Docker Compose is the supported way to run the stack. A native Python setup is included for development.

## Architecture

| Service | Role | Host address |
| --- | --- | --- |
| `rag` | FastAPI (`uvicorn`) | `http://127.0.0.1:8001` |
| `ollama` | Chat and embedding models | not published; `http://ollama:11434` inside Compose |
| `open-webui` | Chat interface | `http://127.0.0.1:3001` |

Open WebUI calls `http://rag:8000/v1` on the Compose network. The model id is `RAG_MODEL_NAME` (`zhaw-rag` in `.env.example`). The RAG container overrides `OLLAMA_BASE_URL` to `http://ollama:11434`.

PDFs are read from `./data/pdfs`. The vector index is the named volume `rag_chroma`, not the `data/chroma` directory used by the native setup.

## Prerequisites

- Docker and Docker Compose v2
- For GPU inference: an NVIDIA driver and Docker Desktop with the WSL2 backend, so the NVIDIA device in `docker-compose.gpu.yml` can be reserved

CPU-only deployment does not need a GPU.

## Initial setup

From the project directory:

```powershell
cd D:\workarea\Qwen_RAG
Copy-Item .env.example .env
```

Edit `.env` before the first start. Values that matter for a normal deployment:

| Variable | Purpose |
| --- | --- |
| `API_KEY` | Bearer token Open WebUI sends to the API |
| `RAG_MODEL_NAME` | Model id shown to Open WebUI |
| `CHAT_MODEL` | Ollama chat model (`qwen3:8b`) |
| `EMBEDDING_MODEL` | Ollama embedding model (`qwen3-embedding:0.6b`) |
| `NUM_CTX` | Ollama context length for chat |
| `EMBEDDING_NUM_GPU` | Optional embedding placement. See below |
| `GENERATION_PROVIDER` | `ollama` (default) or `openai` |

`OLLAMA_BASE_URL` in `.env` applies to the native setup only. Compose replaces it.

## CPU deployment

```powershell
docker compose -f docker-compose.yml up -d --build
```

## GPU deployment

`docker-compose.gpu.yml` reserves the NVIDIA GPU and sets `OLLAMA_MAX_LOADED_MODELS=2`. Use it together with the base file for every Compose command:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

`docker compose up` without the GPU file starts the CPU stack.

## Pull the models

Wait until the `ollama` container is running, then:

```powershell
docker compose -f docker-compose.yml exec ollama ollama pull qwen3:8b
docker compose -f docker-compose.yml exec ollama ollama pull qwen3-embedding:0.6b
```

Add `-f docker-compose.gpu.yml` to both commands when the GPU stack is the one that is running.

## Hardware placement

These settings decide whether models stay loaded and which device runs them.

| Setting | Where it is set | Effect |
| --- | --- | --- |
| `NUM_CTX` | `.env` | Context length sent to Ollama for chat. A larger value reserves more memory for that model. Changing it reloads the chat model. |
| `EMBEDDING_NUM_GPU` | `.env` | Unset: Ollama chooses the device. `0`: embeddings run on the CPU. Any other non-negative integer is passed through as `options.num_gpu`. |
| `OLLAMA_MAX_LOADED_MODELS` | `docker-compose.yml` and `docker-compose.gpu.yml` | Both files set this to `2`, so the chat and embedding models can stay loaded together. |
| `OLLAMA_KEEP_ALIVE` | not set in this repository | Ollama unloads an idle model after 5 minutes. Set it on the `ollama` service to change that. `-1` keeps models loaded; `0` unloads them after each request. |

`EMBEDDING_NUM_GPU=0` only avoids swapping the chat model off the GPU when two models are allowed to stay loaded. With `OLLAMA_MAX_LOADED_MODELS=1`, loading embeddings still unloads the chat model.

### CPU-only

```text
NUM_CTX=8192
EMBEDDING_NUM_GPU=
```

Start with `docker-compose.yml` only. Leave `OLLAMA_KEEP_ALIVE` unset unless models should stay in RAM.

### Consumer GPU with limited VRAM

For an 8 GB card such as an RTX 3050, keep generation on the GPU and embeddings on the CPU:

```text
NUM_CTX=4096
EMBEDDING_NUM_GPU=0
OLLAMA_MAX_LOADED_MODELS=2
OLLAMA_KEEP_ALIVE=-1
```

`OLLAMA_MAX_LOADED_MODELS=2` is already set in `docker-compose.gpu.yml`. `OLLAMA_KEEP_ALIVE` is not; add it to the `ollama` service environment if the chat model should remain loaded between questions. Start with both Compose files.

### Dedicated GPU with enough VRAM

Leave placement automatic so both models use the GPU:

```text
NUM_CTX=8192
EMBEDDING_NUM_GPU=
OLLAMA_MAX_LOADED_MODELS=2
```

Start with both Compose files. Both model weights plus the context cache must fit in VRAM. An 8 GB card does not.

## Ingest PDFs

Put PDF files in `data/pdfs`. Subfolders are included. Stop the API first so it is not writing the Chroma volume at the same time:

```powershell
docker compose -f docker-compose.yml stop rag
docker compose -f docker-compose.yml run --rm rag python scripts/ingest.py
docker compose -f docker-compose.yml start rag
```

Use the same `-f` files that started the stack.

The ingest command indexes new files, reindexes a file whose bytes changed, skips unchanged files and duplicate content, and deletes chunks for PDFs removed from `data/pdfs`. Empty and unreadable PDFs are skipped.

To remove a document from the index, delete it from `data/pdfs` and run the ingest command again.

Changing `EMBEDDING_MODEL`, `CHUNK_SIZE_TOKENS`, or `CHUNK_OVERLAP_TOKENS` makes the existing collection unusable. Remove the `rag_chroma` volume and ingest again.

## Access

- Open WebUI: `http://127.0.0.1:3001`
- Health: `http://127.0.0.1:8001/health`

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
```

`status` is `ok` when the API is up. `ollama_reachable` reports whether the API can call Ollama. Select the `zhaw-rag` model in Open WebUI. The Compose file already sets the API URL and `API_KEY`.

## Volumes

| Volume | Contents |
| --- | --- |
| `rag_chroma` | Vector index |
| `ollama_data` | Pulled models |
| `open_webui_data` | Open WebUI state |
| `./data/pdfs` | Source PDFs, mounted read-only |

`docker compose down` removes containers and keeps these volumes. `docker compose down -v` deletes the volumes, including the index and downloaded models.

## Rebuild, stop, and start

After application code changes:

```powershell
docker compose -f docker-compose.yml up -d --build
```

After `.env` changes, recreate the RAG container:

```powershell
docker compose -f docker-compose.yml up -d --force-recreate rag
```

After a change to `OLLAMA_MAX_LOADED_MODELS` or `OLLAMA_KEEP_ALIVE`, recreate the Ollama container. Include `-f docker-compose.gpu.yml` when that stack is in use.

```powershell
docker compose -f docker-compose.yml stop
docker compose -f docker-compose.yml start
```

`stop` keeps containers. `start` runs them again without a rebuild.

## Optional OpenAI generation

Set `GENERATION_PROVIDER=openai`, plus `OPENAI_MODEL`, `OPENAI_API_KEY`, and `OPENAI_BASE_URL`, then recreate the RAG container.

Embeddings still use local Ollama. Chat requests, including retrieved passages and the conversation sent to the generator, are posted to `OPENAI_BASE_URL`. That sends document text to an external service. Leave the provider on `ollama` when the documents must stay on this machine.

`NUM_CTX` and `TEMPERATURE` are not sent to the OpenAI endpoint.

## Native setup for development

Requires Python 3.11 or newer and Ollama listening at `http://localhost:11434`. This path does not start Open WebUI or the Compose Ollama service. Its index is `data/chroma`, separate from the `rag_chroma` volume.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
ollama pull qwen3:8b
ollama pull qwen3-embedding:0.6b
python scripts\ingest.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The health endpoint is then `http://127.0.0.1:8000/health`. Point a separate Open WebUI at `http://127.0.0.1:8000/v1` with `API_KEY` and the model `zhaw-rag`.

```powershell
pytest
```
