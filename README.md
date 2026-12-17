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

Changing `EMBEDDING_MODEL`, `CHUNK_SIZE_TOKENS`, or `CHUNK_OVERLAP_TOKENS`, or moving to a newer indexing version, makes the existing collection unusable. Remove the `rag_chroma` volume and ingest again. `CHUNK_SIZE_TOKENS` is the maximum section size, not a target length.

The document title is the first bold heading with the largest font size. A larger bold running header can be selected instead of the real title. A title that is not bold, or that exists only in an image, is not detected, and the filename without its extension is used instead. The title is stored as metadata and sent with the section text to the embedding model. When the chunk text already starts with that title, the embedding input is not prefixed again.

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

After application code changes (including system prompt changes):
```powershell
docker compose -f docker-compose.yml up -d --build rag
```

After `.env` changes affecting the RAG service:
```powershell
docker compose -f docker-compose.yml up -d --force-recreate rag
```

After changes to `OLLAMA_MAX_LOADED_MODELS` or `OLLAMA_KEEP_ALIVE`:
```powershell
docker compose -f docker-compose.yml up -d --force-recreate ollama
```

Stop and restart existing containers:
```powershell
docker compose -f docker-compose.yml stop
docker compose -f docker-compose.yml start
```

Include the corresponding Compose override for your deployment mode:
- GPU: `-f docker-compose.gpu.yml`
- Hybrid: `-f docker-compose.remote.yml`

In hybrid mode, Ollama configuration changes must be applied on the remote server.

`stop` and `start` preserve existing containers without rebuilding
or applying configuration changes.

Recreating Ollama unloads its models, which must be loaded again.

## Optional OpenAI generation

> **WARNING: FOR TESTING PURPOSES ONLY. USE ONLY NON-CONFIDENTIAL AND NON-INTERNAL DOCUMENTS.**

Set `GENERATION_PROVIDER=openai`, plus `OPENAI_MODEL`, `OPENAI_API_KEY`, and `OPENAI_BASE_URL`, then recreate the RAG container.

Embeddings and the vector database remain local. However, chat requests, including retrieved document passages and conversation history, are sent to `OPENAI_BASE_URL`. Local storage does not prevent document content from being transmitted to an external service during generation.

Leave the provider on `ollama` when working with confidential documents or when all data must remain on this machine.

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

## Remote GPU deployment

The entire Docker stack can run on a remote Linux server with an NVIDIA GPU.

### Prerequisites

- Docker and Docker Compose
- NVIDIA driver
- NVIDIA Container Toolkit
- SSH access to the server

Verify GPU availability on the server:

```bash
nvidia-smi
sudo docker run --rm --gpus all ubuntu nvidia-smi
```

Clone the repository, create `.env` from `.env.example` and configure the models.

Start the GPU stack:

```bash
sudo docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

Pull the models:

```bash
sudo docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec ollama ollama pull qwen3:8b
sudo docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec ollama ollama pull qwen3-embedding:0.6b
```

Use both Compose files for all subsequent commands, including ingestion.

### Access remote Open WebUI

Establish an SSH tunnel from the local machine:

```bash
ssh -o ExitOnForwardFailure=yes -N -L 3002:127.0.0.1:3001 USER@SERVER
```

Open `http://localhost:3002`.

Keep the SSH tunnel running while using Open WebUI.

## Hybrid development (Remote Ollama)

Hybrid development allows developers to use a remote GPU without running the entire application on the remote server.

| Component | Location |
| --- | --- |
| RAG backend | Local |
| Open WebUI | Local |
| ChromaDB | Local |
| PDF documents | Local |
| Ollama | Remote |
| Embedding and text generation | Remote GPU |

### Remote server setup

Ollama must be running on the remote server with the required models installed.

The Ollama service requires the following port mapping:

```yaml
ports:
  - "127.0.0.1:11434:11434"
```

This makes the Ollama API accessible through the server's loopback interface without exposing it publicly.

### SSH tunnel

Run the following command on the local machine:

```powershell
ssh -o ExitOnForwardFailure=yes -N -L 11435:127.0.0.1:11434 USER@SERVER
```

Port `11435` avoids conflicts with a locally installed Ollama instance using port `11434`.

Keep the SSH tunnel running during development.

Verify connectivity from the Windows host:

```powershell
curl.exe http://127.0.0.1:11435/api/tags
```

Verify connectivity from a local Docker container:

```powershell
docker run --rm python:3.12-slim python -c "import urllib.request; print(urllib.request.urlopen('http://host.docker.internal:11435/api/tags', timeout=10).read().decode())"
```

Both commands should return the available remote models.

### Docker Compose override

`docker-compose.remote.yml` modifies the base configuration:

- Sets `OLLAMA_BASE_URL` to `http://host.docker.internal:11435`.
- Removes the dependency on the local Ollama container using `!reset`.
- Prevents the local Ollama container from starting by default using a Compose profile.

A Docker Compose version supporting `!reset` is required.

Network flow:

Local RAG container → Windows host:11435 → SSH tunnel → server loopback:11434 → remote Ollama container

### Start the local stack

Validate the combined configuration:

```powershell
docker compose -f docker-compose.yml -f docker-compose.remote.yml config
```

Stop the previous local stack:

```powershell
docker compose down
```

Start the hybrid stack:

```powershell
docker compose -f docker-compose.yml -f docker-compose.remote.yml up -d --build
```

Verify running containers:

```powershell
docker compose -f docker-compose.yml -f docker-compose.remote.yml ps
```

Only `rag` and `open-webui` should be running locally.

Open `http://localhost:3001`.

No additional SSH tunnel for Open WebUI is required.

### Hardware configuration

Recommended starting configuration for a remote GPU with sufficient VRAM:

```env
NUM_CTX=8192
EMBED_BATCH_SIZE=16
EMBEDDING_NUM_GPU=
GENERATION_PROVIDER=ollama
```

These settings can be adjusted depending on the available remote hardware.

### Ingest PDFs

Place PDF files in the local `data/pdfs` directory.

```powershell
docker compose -f docker-compose.yml -f docker-compose.remote.yml stop rag
docker compose -f docker-compose.yml -f docker-compose.remote.yml run --rm rag python scripts/ingest.py
docker compose -f docker-compose.yml -f docker-compose.remote.yml start rag
```

PDF processing and vector storage remain local. Embedding computation runs on the remote Ollama instance.

The local and remote vector indexes are independent.

### Stop the local stack

```powershell
docker compose -f docker-compose.yml -f docker-compose.remote.yml down
```

Close the SSH tunnel when it is no longer required.

Use both Compose files for all subsequent local Compose commands.

### Security

- Ollama, RAG and Open WebUI host ports are bound to the loopback interface.
- Remote access is provided through encrypted SSH tunnels.
- No public Ollama API port is required.
- Document chunks, queries and generation prompts are transmitted to the remote Ollama server.
- Only use trusted and authorised remote infrastructure.

## Deployment overview

| Mode | Application | Ollama | Compose files |
| --- | --- | --- | --- |
| Local CPU | Local | Local CPU | Base |
| Local GPU | Local | Local GPU | Base + GPU |
| Remote GPU | Remote | Remote GPU | Base + GPU |
| Hybrid development | Local | Remote GPU | Base + Remote |

Compose files:

- Base: `docker-compose.yml`
- GPU: `docker-compose.gpu.yml`
- Remote: `docker-compose.remote.yml`